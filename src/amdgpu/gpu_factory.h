// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <map>
#include <mutex>
#include <utility>

#include "gpu_allocator.h"
#include "gpu_data_transfer.h"
#include "gpu_info.h"

#include "common/telemetry.h"

namespace gpu_ep {

using ReleaseEpFactory_t = OrtStatus* (*)(OrtEpFactory*);
using CreateEpFactories_t = OrtStatus* (*)(const char*, const OrtApiBase*, const OrtLogger*,
    OrtEpFactory**, size_t, size_t*);

// A backend EP library and the factory it created. Empty when the backend was not built or
// failed to load; load_error then holds the reason, which fails any session that routes to
// this backend.
struct BackendLibrary {
    BackendLibrary() = default;
    BackendLibrary(const BackendLibrary&) = delete;
    BackendLibrary& operator=(const BackendLibrary&) = delete;
    ~BackendLibrary() { Reset(); }

    [[nodiscard]] bool IsLoaded() const noexcept { return factory != nullptr; }

    // Releases the factory, then unloads the library.
    void Reset() noexcept;

    void* library{};
    ReleaseEpFactory_t release{};
    OrtEpFactory* factory{};
    telemetry::GetBackendDataFn telemetry{};
    std::string load_error;
};

struct ProviderFactory : OrtEpFactory, ApiPtrs {
    ProviderFactory(const ApiPtrs& api_ptrs, const OrtApiBase* ort_api_base, const char* ep_name, const OrtLogger* default_logger);
    ~ProviderFactory();

    // Fails with the stored load error if the backend is unavailable. On success also returns
    // the backend factory that owns ep and that backend's telemetry collector (null if it has
    // none), so the caller does not have to read them back from the shared slot below, which a
    // concurrently created session may already have overwritten. devices are the hardware
    // devices selected for the AMDGPU EP.
    Ort::Status CreateBackend(Backend backend, gsl::span<const OrtHardwareDevice* const> devices,
        const OrtSessionOptions* session_options, const OrtLogger* logger, OrtEp*& ep,
        OrtEpFactory*& ep_factory, telemetry::GetBackendDataFn& get_telemetry);

    // Backend factory of the most recently created EP, for the factory-level allocator and
    // data transfer fallbacks that have no session to pin to.
    OrtEpFactory* GetBackendFactory() const noexcept {
        return backend_ep_factory_;
    }

    [[nodiscard]] telemetry::FileWriter& TelemetryWriter() noexcept { return telemetry_writer_; }

    [[nodiscard]] const char* GetVersion() const;
    Ort::Status CheckHipBudget(const OrtHardwareDevice* device, int ordinal);
    Ort::Status CreateBudgetAllocator(OrtEp& ep, OrtEpFactory& owner,
        const OrtMemoryInfo* info, OrtAllocator** out) noexcept;

private:
    [[nodiscard]] const char* GetVendor() const;
    [[nodiscard]] const char* GetName() const;

    Ort::Status GetSupportedDevices(const std::vector<Ort::ConstHardwareDevice>& devices,
    const gsl::span<OrtEpDevice*>& ep_devices, size_t& num_ep_devices) noexcept;

    Ort::Status CreateEp(gsl::span<const OrtHardwareDevice* const> devices,
        gsl::span<const OrtKeyValuePairs* const> ep_metadata,
        const Ort::ConstSessionOptions& session_options, const OrtLogger* logger, OrtEp*& ep);

    void ReleaseEp(OrtEp* ep) const;

    [[nodiscard]] uint32_t GetVendorId() const;

    // Ort::Status ValidateCompiledModelCompatibilityInfo(const std::vector<Ort::ConstHardwareDevice>& devices,
    //      std::string_view compatibility_info, OrtCompiledModelCompatibility* model_compatibility);

    Ort::Status CreateAllocator(const OrtMemoryInfo* memory_info,
        const OrtKeyValuePairs* allocator_options, OrtAllocator** allocator);

    void ReleaseAllocator(OrtAllocator* allocator) const;

    Ort::Status CreateDataTransfer(OrtDataTransferImpl** data_transfer);

    [[nodiscard]] bool IsStreamAware() const;

    Ort::Status CreateSyncStreamForDevice(const OrtMemoryDevice* memory_device,
        const OrtKeyValuePairs* stream_options, OrtSyncStreamImpl** stream) const;

    Ort::Status GetHardwareDeviceIncompatibilityDetails(const OrtHardwareDevice* device,
        OrtDeviceEpIncompatibilityDetails* details) const;

    Ort::Status CreateExternalResourceImporterForDevice(const OrtEpDevice* ep_device,
        OrtExternalResourceImporterImpl** out_importer) const;

    Ort::Status GetNumCustomOpDomains(size_t* num_domains) const;
    Ort::Status GetCustomOpDomains(OrtCustomOpDomain** domains, size_t num_domains) const;

    OrtEpFactory* backend_ep_factory_{};
    telemetry::FileWriter telemetry_writer_;
    const Ort::Logger default_logger_{};

    std::string ep_name_;
    static constexpr std::string_view version_{"0.1.0"};

    // Loads one backend into its slot. A failure is only recorded in the slot, not raised.
    void LoadBackend(BackendLibrary& backend, Backend kind, const PathString& file,
        const char* registration_name, const OrtApiBase* ort_api_base, const OrtLogger* default_logger);

    [[nodiscard]] const BackendLibrary& FindBackend(Backend backend) const noexcept;

    // Declared before the allocators below so those are destroyed first, even when the
    // constructor throws: they call into the backend factories.
    BackendLibrary dml_backend_;
    BackendLibrary mgx_backend_;
    BackendLibrary hip_backend_;

    // Only HIP budget allocators are session-owned. ORT returns them via
    // the umbrella factory after the creating EP may already be gone.
    mutable std::mutex budget_mutex_;
    std::map<int, bool> hip_budget_support_;  // Verified ordinal in this factory's HIP backend.
    mutable std::map<OrtAllocator*, OrtEpFactory*> budget_allocators_;

    // Backends that can contribute custom op schemas. Filled as each backend
    // factory is created, so it only holds backends that were built and loaded.
    std::vector<OrtEpFactory*> custom_op_backends_;

    OrtHardwareDevice* virtual_device_{};

    // Owned memory infos registered with each OrtEpDevice (a default and a pinned one per
    // device). These must outlive the EpDevice objects that reference them.
    std::vector<OrtMemoryInfo*> memory_infos_;

    // One allocator per (device memory type, device id). ORT registers a separate shared
    // allocator per OrtMemoryInfo and rejects an allocator it has already registered, and it
    // matches them at unload by the device each allocator's Info() reports; sharing one
    // instance across memory types or devices leaves the others unmatched (use-after-free on
    // the factory during teardown).
    std::map<std::pair<OrtDeviceMemoryType, int>, std::unique_ptr<Allocator>> allocators_;
};

}  // namespace gpu_ep
