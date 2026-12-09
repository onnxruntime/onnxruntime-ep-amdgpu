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

    ProviderFactory& factory_;
    OrtEp* backend_ep_{};
    // Backend factory that created this EP's backend_ep_; captured per-EP (see PR for why).
    OrtEpFactory* backend_ep_factory_{};

    std::string ep_name_;
    telemetry::Backend backend_{telemetry::Backend::Unknown};
    std::optional<telemetry::Logger> telemetry_;
    mutable std::once_flag telemetry_once_;
    const Ort::Logger logger_{};
};

}  // namespace gpu_ep
