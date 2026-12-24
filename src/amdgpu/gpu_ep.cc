// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <filesystem>

#include "gpu_info.h"
#include "gpu_ep.h"

#include "gpu_options.h"
#include "mgx_options.h"
#include "gpu_routing_policy.h"  // select_backend, model_arch_hash, is_webnn
#include "hip/utils.h"           // hipGetDeviceProperties for ASIC-based backend routing
#include "common/env_var.h"      // ParseEnvironmentVariableWithDefault (routing trace)
#include "onnxruntime_env_config_keys.h"  // kOrtEnvAllowVirtualDevices (skip HIP probe on the virtual/compiler path)

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>
#include <iostream>
#include <string>
#include <string_view>

#include "common/telemetry.h"

#define EP_CALL_T(backend, fn, defval, ...)                            \
    do {                                                               \
        return (backend != nullptr &&                                  \
                backend->fn != nullptr) ?                              \
                    backend->fn(backend, __VA_ARGS__) : defval;        \
    } while (0)

#define EP_CALL_S(backend, fn, ...)                                    \
    do {                                                               \
        if (backend == nullptr) {                                      \
            return MAKE_STATUS(ORT_EP_FAIL, #fn ": invalid backend");  \
        }                                                              \
        if (backend->fn != nullptr) {                                  \
            RETURN_IF_ERROR(backend->fn(backend, __VA_ARGS__));        \
        }                                                              \
        return STATUS_OK;                                              \
    } while (0)

#define EP_CALL_V(backend, fn, ...)                                    \
    do {                                                               \
        if (backend != nullptr && backend->fn != nullptr) {            \
            backend->fn(backend, __VA_ARGS__);                         \
        }                                                              \
    } while (0)


namespace gpu_ep {

namespace {

Backend BackendForProfile(Profile profile) noexcept {
    switch (profile) {
        case Profile::Hip:
            return Backend::Hip;
#ifdef USE_DML
        case Profile::Eager:
        case Profile::DirectX:
            return Backend::DirectML;
#endif
        case Profile::Auto:
        case Profile::Optimized:
        case Profile::MIGraphX:
        default:
            // Without DirectML support the wrapper always runs on MIGraphX.
            return Backend::MIGraphX;
    }
}

telemetry::Backend ToTelemetryBackend(Backend backend) noexcept {
    switch (backend) {
        case Backend::DirectML:
            return telemetry::Backend::DirectML;
        case Backend::MIGraphX:
            return telemetry::Backend::MIGraphX;
        case Backend::Hip:
            return telemetry::Backend::Hip;
    }
    return telemetry::Backend::Unknown;
}

// Return the matched HIP ordinal, or the caller's fallback if the device is
// missing or its LUID cannot be matched. HIP and DXGI can enumerate adapters in different
// orders, so the DXGI adapter number is not a HIP ordinal.
int HipDeviceFor(const OrtHardwareDevice* device) noexcept {
    constexpr int fallback = 0;
    if (device == nullptr) {
        return fallback;
    }
    const char* luid_str = Ort::ConstHardwareDevice{device}.Metadata().GetValue("LUID");
    if (luid_str == nullptr) {
        return fallback;
    }
    const uint64_t luid = std::strtoull(luid_str, nullptr, 10);
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        return fallback;
    }
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) {
            continue;
        }
        uint64_t hip_luid = 0;
        std::memcpy(&hip_luid, prop.luid, sizeof(hip_luid));
        if (hip_luid == luid) {
            return i;
        }
    }
    return fallback;
}

std::optional<std::array<unsigned, 4>> ParsePciAddress(std::string_view address) noexcept {
    constexpr std::array separators{':', ':', '.'};
    std::array<unsigned, 4> fields{};
    for (size_t i = 0; i < fields.size(); ++i) {
        const auto length = i == separators.size() ? address.size() : address.find(separators[i]);
        if (!length || length == std::string_view::npos)
            return std::nullopt;
        const auto* end = address.data() + length;
        const auto result = std::from_chars(address.data(), end, fields[i], 16);
        if (result.ec != std::errc{} || result.ptr != end)
            return std::nullopt;
        if (i < separators.size())
            address.remove_prefix(length + 1);
    }
    if (fields[1] > 255 || fields[2] > 31 || fields[3] > 7)
        return std::nullopt;
    return fields;
}

// Budgeted sessions require positive hardware identification, including when
// HIP visibility has been restricted to a single device.
int HipBudgetDeviceFor(const OrtHardwareDevice& device) {
    const auto metadata = Ort::ConstHardwareDevice{&device}.Metadata();
    std::optional<uint64_t> luid;
    if (const char* value = metadata.GetValue("LUID"); value && *value) {
        uint64_t parsed = 0;
        const auto* end = value + std::strlen(value);
        const auto result = std::from_chars(value, end, parsed);
        if (result.ec != std::errc{} || result.ptr != end)
            return -1;
        if (parsed)
            luid = parsed;
    }
    std::optional<std::array<unsigned, 4>> address;
    if (const char* value = metadata.GetValue("pci_bus_id"); value && *value) {
        address = ParsePciAddress(value);
        if (!address)
            return -1;
    }
    int count = 0;
    if ((!luid && !address) || hipGetDeviceCount(&count) != hipSuccess)
        return -1;

    int match = -1;
    for (int i = 0; i < count; ++i) {
        if (luid) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, i) != hipSuccess)
                continue;
            uint64_t candidate = 0;
            std::memcpy(&candidate, prop.luid, sizeof(candidate));
            if (candidate != *luid)
                continue;
        }
        if (address) {
            char candidate[32]{};
            if (hipDeviceGetPCIBusId(candidate, static_cast<int>(sizeof(candidate)), i) != hipSuccess ||
                ParsePciAddress(candidate) != address)
                continue;
        }
        if (match >= 0)
            return -1;
        match = i;
    }
    return match;
}

}  // namespace

ExecutionProvider::ExecutionProvider(ProviderFactory& factory, std::string_view ep_name,
        gsl::span<const OrtHardwareDevice* const> devices, const Ort::ConstSessionOptions& session_options,
        const OrtLogger* logger)
    : OrtEp{NegotiatedOrtApiVersion()},
      ApiPtrs{factory.ort_api, factory.ep_api, factory.model_editor_api},
      factory_{factory}, ep_name_{ep_name}, logger_{logger}
{
    OrtEp::GetName = [](const OrtEp* this_) noexcept {
        API_CALL_T(const ExecutionProvider, this_, GetName, "");
    };
    OrtEp::GetCapability = [](OrtEp* this_, const OrtGraph* graph,
                              OrtEpGraphSupportInfo* graph_support_info) noexcept {
        API_CALL_S(ExecutionProvider, this_, GetCapability, graph, graph_support_info);
    };
    OrtEp::Compile = [](OrtEp* this_, const OrtGraph** graphs, const OrtNode** fused_nodes,
                        size_t count, OrtNodeComputeInfo** node_compute_infos, OrtNode** ep_context_nodes) noexcept {
        API_CALL_S(ExecutionProvider, this_, Compile, graphs, fused_nodes, count,
            node_compute_infos, ep_context_nodes);
    };
    OrtEp::ReleaseNodeComputeInfos = [](OrtEp* this_, OrtNodeComputeInfo** node_compute_infos,
                                        size_t num_node_compute_info) noexcept {
        API_CALL_V(ExecutionProvider, this_, ReleaseNodeComputeInfos, node_compute_infos, num_node_compute_info);
    };
    // TODO: OrtEp::GetPreferredDataLayout = []
    // TODO: OrtEp::ShouldConvertDataLayoutForOp = []
    OrtEp::SetDynamicOptions = [](OrtEp* this_, const char* const* option_keys, const char* const* option_values,
            size_t num_options) noexcept {
        API_CALL_S(ExecutionProvider, this_, SetDynamicOptions, option_keys, option_values, num_options);
    };
    OrtEp::OnRunStart = [](OrtEp* this_, const OrtRunOptions* run_options) noexcept {
        API_CALL_S(ExecutionProvider, this_, OnRunStart, run_options);
    };
    OrtEp::OnRunEnd = [](OrtEp* this_, const OrtRunOptions* run_options, bool sync_stream) noexcept {
        API_CALL_S(ExecutionProvider, this_, OnRunEnd, run_options, sync_stream);
    };
#if ORT_API_VERSION >= 27
    OrtEp::OnSessionInitializationEnd = [](OrtEp* this_) noexcept {
        API_CALL_S(ExecutionProvider, this_, OnSessionInitializationEnd);
    };
#endif
    // Wired for every profile so allocators resolve through this EP rather than factory_'s
    // process-global backend slot, which the next session's CreateEp overwrites.
    OrtEp::CreateAllocator = [](OrtEp* this_, const OrtMemoryInfo* memory_info,
                                OrtAllocator** allocator) noexcept {
        API_CALL_S(ExecutionProvider, this_, CreateAllocator, memory_info, allocator);
    };
    OrtEp::CreateSyncStreamForDevice = [](OrtEp* this_, const OrtMemoryDevice* memory_device,
                                          OrtSyncStreamImpl** stream) noexcept {
        API_CALL_S(ExecutionProvider, this_, CreateSyncStreamForDevice, memory_device, stream);
    };
    OrtEp::GetCompiledModelCompatibilityInfo = [](OrtEp* this_, const OrtGraph* graph) noexcept {
        API_CALL_T(ExecutionProvider, this_, GetCompiledModelCompatibilityInfo, "", graph);
    };
    OrtEp::GetKernelRegistry = [](OrtEp* this_, const OrtKernelRegistry** kernel_registry) noexcept {
        API_CALL_S(ExecutionProvider, this_, GetKernelRegistry, kernel_registry);
    };
    // TODO: OrtEp::IsConcurrentRunSupported = []

    std::string lowercase{ep_name_};
    std::transform(lowercase.begin(), lowercase.end(), lowercase.begin(), ::tolower);

    OrtKeyValuePairs* ort_key_value_pairs;
    THROW_IF_ERROR(ort_api.GetSessionOptionsConfigEntries(session_options, &ort_key_value_pairs));

    const Ort::KeyValuePairs key_value_pairs{ort_key_value_pairs};
    const auto config_entries = key_value_pairs.GetKeyValuePairs();
    const std::string ep_prefix{"ep." + lowercase + "."};

    // Owned, so every throw below (e.g. a session routed to an unavailable backend) releases it.
    Ort::SessionOptions local_session_options;

    // This is a model-wide session request, separate from provider options.
    // Consume it here so ordinary backends never see internal accounting keys.
    ProviderOptions budget;
    ProviderOptions provider_options;
    for (const auto& [key, value] : config_entries) {
        if (key.rfind("genai.model_budget.", 0) == 0) {
            budget.emplace(key, value);
        } else if (key.rfind(ep_prefix, 0) == 0) {
            provider_options.emplace(key.substr(ep_prefix.length()), value);
        } else {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(local_session_options, key.c_str(), value.c_str()));
        }
    }

    const ProviderInfo info{provider_options};
    hip_budget_ = !budget.empty();

    // Virtual-device / compiler-process context: the host sets env config allow_virtual_devices=1 for the WebNN
    // compiler process. On that path we MUST route to DirectX and never probe HIP — amdhip64 is delay-loaded and
    // statically imports the win32k-locked user32/gdi32, so calling hipGetDeviceProperties under the compiler-process
    // Win32k lockdown raises a delay-load failure (0xC06D007E) and crashes the process. (Browsers that register us as
    // MIGraphXExecutionProvider do not inject model_fw=webnn, so the model_fw check alone is insufficient.)
    bool allow_virtual = false;
    {
        OrtKeyValuePairs* env_cfg = nullptr;
        if (ep_api.GetEnvConfigEntries(&env_cfg) == nullptr && env_cfg != nullptr) {
            Ort::ConstKeyValuePairs kv{env_cfg};
            std::vector<const char*> keys, values;
            kv.GetKeyValuePairs(keys, values);
            for (size_t i = 0; i < keys.size(); ++i) {
                if (strcmp(keys[i], kOrtEnvAllowVirtualDevices) == 0 && strcmp(values[i], "1") == 0) {
                    allow_virtual = true;
                    break;
                }
            }
        }
    }

    // Dispatch half of the WebNN compile/dispatch separation. The host loads the precompiled EPContext
    // blob with session.disable_model_compile=1; that blob was produced by the DirectX/DML backend in the
    // compiler process, so the dispatch session MUST route to DirectX to consume it. The browser does not
    // inject model_fw=webnn and the WebNN model carries no model_arch, so without this signal the gfx1151
    // Auto heuristic falls through to the gfx11 -> MIGraphX bucket and the MIGraphX backend fails to load
    // the DML blob ("EP_FAIL: Failed to call function"). Scoped to the Auto profile so explicit backends win.
    bool dispatch_precompiled = false;
    for (const auto& [key, value] : config_entries) {
        if (key == "session.disable_model_compile" && value == "1") {
            dispatch_precompiled = true;
            break;
        }
    }

    int budget_ordinal = -1;
    if (hip_budget_) {
        if (allow_virtual || is_webnn(info.model_fw))
            throw std::invalid_argument("HIP model budgeting does not support WebNN sessions");
        if (info.profile != Profile::Hip || devices.size() != 1)
            throw std::invalid_argument("HIP model budgeting requires one explicitly selected HIP device");
        budget_ordinal = HipBudgetDeviceFor(*devices.front());
        if (budget_ordinal < 0 || info.device_id.value_or(budget_ordinal) != budget_ordinal)
            throw std::invalid_argument("Model budget requires a matching HIP device");
    }

    // Telemetry is an internal EP facility. It is enabled by default and uses the
    // platform default directory (LocalLow on Windows).
    telemetry::Config telemetry_config;
    telemetry_config.enabled = true;
    telemetry_config.file = true;
    telemetry_.emplace(std::move(telemetry_config), &factory_.TelemetryWriter());

    // Resolved-profile name for the routing trace (below). Covers every Profile value so the trace
    // never mislabels an explicit profile (e.g. Optimized/Hip are not DirectML). Auto is always
    // resolved to a concrete backend before this is called.
    const auto profile_name = [](Profile p) -> const char* {
        switch (p) {
            case Profile::MIGraphX:  return "MIGraphX";
            case Profile::DirectX:   return "DirectX";
            case Profile::Hip:       return "Hip";
            case Profile::Eager:     return "Eager";
            case Profile::Optimized: return "Optimized";
            case Profile::Auto:      return "Auto";
        }
        return "Auto";
    };

    // Heuristic backend selection for the Auto profile (explicit profiles honored as-is). Policy and
    // priority order live in gpu_routing_policy.h select_backend(); this just supplies the ASIC.
    // QA routing observability (ORT_AMDGPU_TRACE_ROUTING): follows the MIGRAPHX_TRACE_* convention —
    // env-gated, direct-to-stdout, greppable "[amdgpu-routing]" marker with key=value fields.
    const auto route_by_heuristic = [&]() -> Profile {
        const bool trace = ParseEnvironmentVariableWithDefault<bool>("ORT_AMDGPU_TRACE_ROUTING", false);
        // WebNN always targets the DirectX/DML backend. Short-circuit before the HIP ASIC probe so the
        // compiler-process / device-less path never initializes the HIP runtime: amdhip64 statically
        // imports the win32k-locked user32/gdi32, which are unavailable under the Win32k-disable sandbox
        // mitigation that the WebNN compiler process runs with. (Delay-loading HIP keeps the DLL off the
        // load-time surface; skipping the call here keeps it off the run-time surface too.)
        if (allow_virtual || (dispatch_precompiled && info.profile == Profile::Auto) ||
            (is_webnn(info.model_fw) && info.profile == Profile::Auto)) {
            if (trace) {
                const char* why = allow_virtual ? "virtual-device"
                                : dispatch_precompiled ? "dispatch-precompiled(disable_model_compile)"
                                : "model_fw=webnn";
                std::cout << "[amdgpu-routing] " << why
                          << " -> DirectX (skip HIP probe)" << std::endl;
            }
            return Profile::DirectX;
        }
        hipDeviceProp_t prop{};
        // With several selected devices the backend picks the one it runs on; route by the first.
        const int routing_device = HipDeviceFor(devices.empty() ? nullptr : devices.front());
        if (hipGetDeviceProperties(&prop, info.device_id.value_or(routing_device)) != hipSuccess) {
            if (trace) {
                std::cout << "[amdgpu-routing] hipGetDeviceProperties failed -> MIGraphX (default)"
                          << std::endl;
            }
            return Profile::MIGraphX;  // preserve the historical default on query failure
        }

        Profile chosen = select_backend(prop.gcnArchName, model_arch_hash(info.model_arch),
                                              is_webnn(info.model_fw), info.profile);

        if (info.profile != Profile::Auto) {
            if (info.profile == Profile::Hip && info.profile != chosen)
            {
                std::cout << "[warn] explicit profile: " << profile_name(info.profile)
                          << ", does not match ideal profile: " << profile_name(chosen)
                          << ", might encounter issues."
                          << std::endl;
            }
            chosen = info.profile;
        }
        if (trace) {
            std::cout << "[amdgpu-routing] arch=\"" << prop.gcnArchName << "\""
                      << " model_arch=" << (info.model_arch ? *info.model_arch : "(none)")
                      << " model_fw=" << (info.model_fw ? *info.model_fw : "(none)")
                      << " -> " << profile_name(chosen)
                      << std::endl;
        }
        return chosen;
    };

    const auto create_backend = [&](Backend backend) {
        THROW_IF_ERROR(factory.CreateBackend(backend, devices, local_session_options, logger,
            backend_ep_, backend_ep_factory_, backend_get_telemetry_));
    };

    const auto create_hip_backend = [&] {
        // Hip shares the AMDGPU EP name: forward ep.<amdgpu>.* except owned "profile".
        for (const auto& [key, value] : config_entries) {
            if (key.rfind(ep_prefix, 0) != 0) {
                continue;
            }
            if (key.substr(ep_prefix.length()) == provider_option::kProfile) {
                continue;
            }
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(local_session_options, key.c_str(), value.c_str()));
        }
        create_backend(Backend::Hip);
    };

    const auto create_migraphx_backend = [&] {
        const auto get_name = [](const std::string_view sv) {
            return std::string{"ep."}.append(kMIGraphXBackend).append(".").append(sv);
        };
        if (info.device_id.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kDeviceId).c_str(),
                std::to_string(info.device_id.value()).c_str()));
        }
        if (info.cache_dir.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kCacheDir).c_str(),
                info.cache_dir.value().string().c_str()));
        }
        if (info.disable_caching.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kDisableCaching).c_str(),
                std::to_string(info.disable_caching.value()).c_str()));
        }
        if (info.force_recompile.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kForceRecompile).c_str(),
                std::to_string(info.force_recompile.value()).c_str()));
        }
        if (info.precompile_at_load.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kPrecompileAtLoad).c_str(),
                std::to_string(info.precompile_at_load.value()).c_str()));
        }
        if (info.exhaustive_tune.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kExhaustiveTune).c_str(),
                std::to_string(info.exhaustive_tune.value()).c_str()));
        }
        if (info.hiprtc_disable_processes.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kHiprtcDisableProcesses).c_str(),
                std::to_string(info.hiprtc_disable_processes.value()).c_str()));
        }
        if (info.compute_mode.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kComputeMode).c_str(),
                info.compute_mode.value().c_str()));
        }
        if (info.mlss_use_specific_ops.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kMlssUseSpecificOps).c_str(),
                info.mlss_use_specific_ops.value().c_str()));
        }
        if (info.cpu_control_flow.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kCpuControlFlow).c_str(),
                info.cpu_control_flow.value() ? "1" : "0"));
        }
        if (info.model_arch.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kModelArch).c_str(),
                info.model_arch.value().c_str()));
        }
        if (info.hip_graph_enable.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kHipGraphEnable).c_str(),
                info.hip_graph_enable.value().c_str()));
        }
        // Relay static seq-padding options to the backend, which implements pad/slice.
        if (info.static_pad_seq.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kStaticPadSeq).c_str(),
                info.static_pad_seq.value().c_str()));
        }
        if (info.static_pad_seq_len.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kStaticPadSeqLen).c_str(),
                info.static_pad_seq_len.value().c_str()));
        }
        if (info.static_pad_inputs.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kStaticPadInputs).c_str(),
                info.static_pad_inputs.value().c_str()));
        }
        if (info.static_pad_outputs.has_value()) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(
                local_session_options,
                get_name(mgx_ep::provider_option::kStaticPadOutputs).c_str(),
                info.static_pad_outputs.value().c_str()));
        }
        create_backend(Backend::MIGraphX);
    };

    // Explicit profile is honored; Auto/Optimized derives from (ASIC, model_arch). select_backend()
    // (inside route_by_heuristic) applies both, so the result covers every profile value.
    // DirectML not built (e.g. Linux): DirectML/Eager profiles map to MIGraphX here.
    backend_ = hip_budget_ ? Backend::Hip : BackendForProfile(route_by_heuristic());

    if (hip_budget_) {
        THROW_IF_ERROR(factory.CheckHipBudget(devices.front(), budget_ordinal));
        // Pin the actual ordinal even when the caller did not specify one.
        if (!info.device_id) {
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(local_session_options,
                (ep_prefix + "device_id").c_str(), std::to_string(budget_ordinal).c_str()));
        }
        for (const auto& [key, value] : budget)
            THROW_IF_ERROR(ort_api.AddSessionConfigEntry(local_session_options, key.c_str(), value.c_str()));
    }

    // A routed backend that failed to load fails session creation with its stored load error,
    // whether it was chosen explicitly or by Auto.
    switch (backend_) {
        case Backend::DirectML:
            create_backend(Backend::DirectML);
            break;
        case Backend::Hip:
            create_hip_backend();
            break;
        case Backend::MIGraphX:
            create_migraphx_backend();
            break;
    }
}

ExecutionProvider::~ExecutionProvider() {
    // Release backend_ep_ via the factory that created THIS EP (backend_ep_factory_), not the
    // shared factory_ field. Frees all session-scoped resources (allocator, D3D12/DML devices,
    // execution context, heaps, kernel registry).
    if (backend_ep_ != nullptr) {
        if (backend_ep_factory_ != nullptr && backend_ep_factory_->ReleaseEp != nullptr) {
            backend_ep_factory_->ReleaseEp(backend_ep_factory_, backend_ep_);
        }
        backend_ep_ = nullptr;
    }
}

const char* ExecutionProvider::GetName() const noexcept {
    return ep_name_.c_str();
}

Ort::Status ExecutionProvider::GetCapability(const OrtGraph* graph,
    OrtEpGraphSupportInfo* graph_support_info) const noexcept
{
    EP_CALL_S(backend_ep_, GetCapability, graph, graph_support_info);
}

Ort::Status ExecutionProvider::Compile(const OrtGraph** graphs, const OrtNode** fused_nodes, size_t count,
    OrtNodeComputeInfo** node_compute_infos, OrtNode** ep_context_nodes) const noexcept
{
    if (backend_ep_ == nullptr) {
        return MAKE_STATUS(ORT_EP_FAIL, "Compile: invalid backend");
    }
    if (backend_ep_->Compile != nullptr) {
        RETURN_IF_ERROR(backend_ep_->Compile(backend_ep_, graphs, fused_nodes, count,
            node_compute_infos, ep_context_nodes));
    }
    if (count > 0 && graphs != nullptr) {
        LogTelemetry(Ort::ConstGraph{graphs[0]});
    }
    return STATUS_OK;
}

void ExecutionProvider::LogTelemetry(const Ort::ConstGraph& graph) const noexcept try {
    if (!telemetry_ || !telemetry_->IsEnabled()) {
        return;
    }
    std::call_once(telemetry_once_, [&] {
        // Generic, backend-agnostic fields collected by the wrapper.
        telemetry::Record record;
        record.SetEpVersion(factory_.GetVersion())
              .SetBackend(ToTelemetryBackend(backend_))
              .SetParentProcess(telemetry::ParentProcessName());
        const std::filesystem::path model_path{graph.GetModelPath()};
        if (model_path.has_filename()) {
            record.SetModelName(model_path.filename().string());
        }
        if (const telemetry::GetBackendDataFn collect = backend_get_telemetry_; collect != nullptr) {
            telemetry::BackendData data{};
            if (collect(backend_ep_, &data)) {
                record.Merge(data);
            }
        }
        telemetry_->Write(record);
    });
} catch (const std::exception&) {
    // Telemetry must never disrupt inference.
}

void ExecutionProvider::ReleaseNodeComputeInfos(OrtNodeComputeInfo** node_compute_info,
    size_t num_node_compute_info) const noexcept
{
    EP_CALL_V(backend_ep_, ReleaseNodeComputeInfos, node_compute_info, num_node_compute_info);
}

Ort::Status ExecutionProvider::SetDynamicOptions(const char* const* option_keys,
    const char* const* option_values, size_t num_options) const
{
    // TODO: check if the profile changed
    EP_CALL_S(backend_ep_, SetDynamicOptions, option_keys, option_values, num_options);
}

Ort::Status ExecutionProvider::OnRunStart(const OrtRunOptions* run_options) const noexcept {
    EP_CALL_S(backend_ep_, OnRunStart, run_options);
}

Ort::Status ExecutionProvider::CreateAllocator(const OrtMemoryInfo* memory_info,
    OrtAllocator** allocator) const noexcept {
    if (hip_budget_)
        return factory_.CreateBudgetAllocator(*backend_ep_, *backend_ep_factory_, memory_info, allocator);
    // DirectML implements this on its OrtEp; migraphx and hip implement it on their factory.
    // Prefer the former, as ORT itself does. The explicit null check is needed because
    // EP_CALL_S reports a missing function pointer as success, leaving *allocator unset.
    if (backend_ep_ != nullptr && backend_ep_->CreateAllocator != nullptr) {
        EP_CALL_S(backend_ep_, CreateAllocator, memory_info, allocator);
    }
    if (backend_ep_factory_ == nullptr) {
        return MAKE_STATUS(ORT_EP_FAIL, "CreateAllocator: invalid backend factory");
    }
    RETURN_IF_ERROR(backend_ep_factory_->CreateAllocator(backend_ep_factory_, memory_info,
        nullptr /*allocator_options*/, allocator));
    return STATUS_OK;
}

Ort::Status ExecutionProvider::OnRunEnd(const OrtRunOptions* run_options, bool sync_stream) const noexcept {
    EP_CALL_S(backend_ep_, OnRunEnd, run_options, sync_stream);
}

Ort::Status ExecutionProvider::OnSessionInitializationEnd() const noexcept {
    if (backend_ep_ == nullptr) {
        return MAKE_STATUS(ORT_EP_FAIL, "OnSessionInitializationEnd: invalid backend");
    }
#if ORT_API_VERSION >= 27
    if (NegotiatedOrtApiVersion() >= kSessionInitEndApiVersion &&
        backend_ep_->OnSessionInitializationEnd != nullptr) {
        RETURN_IF_ERROR(backend_ep_->OnSessionInitializationEnd(backend_ep_));
    }
#endif
    return STATUS_OK;
}

Ort::Status ExecutionProvider::CreateSyncStreamForDevice(const OrtMemoryDevice* memory_device,
    OrtSyncStreamImpl** stream) const
{
    EP_CALL_S(backend_ep_, CreateSyncStreamForDevice, memory_device, stream);
}

Ort::Status ExecutionProvider::GetKernelRegistry(const OrtKernelRegistry** kernel_registry) const {
    EP_CALL_S(backend_ep_, GetKernelRegistry, kernel_registry);
}

const char* ExecutionProvider::GetCompiledModelCompatibilityInfo(const OrtGraph* graph) const {
    EP_CALL_T(backend_ep_, GetCompiledModelCompatibilityInfo, "", graph);
}

}  // namespace gpu_ep
