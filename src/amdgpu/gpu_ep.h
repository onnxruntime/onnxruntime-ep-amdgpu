// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <mutex>
#include <optional>
#include <string>

#include "common/telemetry.h"

#include "gpu_info.h"
#include "gpu_factory.h"

namespace gpu_ep {

struct ExecutionProvider : OrtEp, ApiPtrs {
    // devices are the hardware devices selected for this EP; may be empty.
    ExecutionProvider(ProviderFactory& factory, std::string_view ep_name,
        gsl::span<const OrtHardwareDevice* const> devices, const Ort::ConstSessionOptions& session_options,
        const OrtLogger* logger);
    ~ExecutionProvider();

private:
    [[nodiscard]] const char* GetName() const noexcept;

    Ort::Status GetCapability(const OrtGraph* graph,
        OrtEpGraphSupportInfo* graph_support_info) const noexcept;

    Ort::Status Compile(const OrtGraph** graphs, const OrtNode** fused_nodes, size_t count,
        OrtNodeComputeInfo** node_compute_infos, OrtNode** ep_context_nodes) const noexcept;

    void ReleaseNodeComputeInfos(OrtNodeComputeInfo** node_compute_info, size_t num_node_compute_info) const noexcept;

    [[nodiscard]] Ort::Status SetDynamicOptions(const char* const* option_keys,
        const char* const* option_values, size_t num_options) const;

    Ort::Status OnRunStart(const OrtRunOptions* run_options) const noexcept;
    Ort::Status OnRunEnd(const OrtRunOptions* run_options, bool sync_stream) const noexcept;
    Ort::Status OnSessionInitializationEnd() const noexcept;
    Ort::Status CreateAllocator(const OrtMemoryInfo* memory_info, OrtAllocator** allocator) const noexcept;
    Ort::Status CreateSyncStreamForDevice(const OrtMemoryDevice* memory_device, OrtSyncStreamImpl** stream) const;
    [[nodiscard]] const char* GetCompiledModelCompatibilityInfo(const OrtGraph* graph) const;
    Ort::Status GetKernelRegistry(const OrtKernelRegistry** kernel_registry) const;

    void LogTelemetry(const Ort::ConstGraph& graph) const noexcept;

    bool hip_budget_{};
    ProviderFactory& factory_;
    OrtEp* backend_ep_{};
    // Backend factory that created this EP's backend_ep_, and that backend's telemetry
    // collector. Held per-EP: the factory's shared slot is overwritten by every later
    // umbrella EP, possibly on a different backend (see PR for the cross-backend UAF details).
    OrtEpFactory* backend_ep_factory_{};
    telemetry::GetBackendDataFn backend_get_telemetry_{};

    std::string ep_name_;
    Backend backend_{Backend::MIGraphX};
    std::optional<telemetry::Logger> telemetry_;
    mutable std::once_flag telemetry_once_;
    const Ort::Logger logger_{};
};

}  // namespace gpu_ep
