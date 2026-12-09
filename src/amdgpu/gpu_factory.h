// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <map>
#include <utility>

#include "gpu_allocator.h"
#include "gpu_data_transfer.h"

#include "common/telemetry.h"

namespace gpu_ep {

struct ProviderFactory : OrtEpFactory, ApiPtrs {
    ProviderFactory(const ApiPtrs& api_ptrs, const OrtApiBase* ort_api_base, const char* ep_name, const OrtLogger* default_logger);
    ~ProviderFactory();

    Ort::Status CreateDirectXBackend(const OrtSessionOptions* session_options, const OrtLogger* logger, OrtEp*& ep) {
#ifdef USE_DML
        RETURN_IF_ERROR(dml_ep_factory_->CreateEp(dml_ep_factory_, nullptr, nullptr, 0, session_options, logger, &ep));
        backend_ep_factory_ = dml_ep_factory_;
        backend_get_telemetry_ = dml_get_telemetry_;
        return STATUS_OK;
#else
        (void)session_options;
        (void)logger;
        (void)ep;
        return MAKE_STATUS(ORT_FAIL,
            "DirectML backend requested, but the AMDGPU EP was not built with DirectML support");
#endif
    }

#ifdef USE_MIGRAPHX
    Ort::Status CreateMIGraphXBackend(const OrtSessionOptions* session_options, const OrtLogger* logger, OrtEp*& ep) {
        RETURN_IF_ERROR(mgx_ep_factory_->CreateEp(mgx_ep_factory_, nullptr, nullptr, 0, session_options, logger, &ep));
        backend_ep_factory_ = mgx_ep_factory_;
        backend_get_telemetry_ = mgx_get_telemetry_;
        return STATUS_OK;
    }
#endif

    // devices are the hardware devices selected for the AMDGPU EP; the backend picks among them.
    Ort::Status CreateHipBackend(gsl::span<const OrtHardwareDevice* const> devices,
        const OrtSessionOptions* session_options, const OrtLogger* logger, OrtEp*& ep) {
        // null when not built with hip support.
        if (hip_ep_factory_ == nullptr) {
            return MAKE_STATUS(ORT_FAIL,
                "hip backend requested (profile=hip), but the AMDGPU EP was not built with hip support");
        }
        const std::vector<const OrtKeyValuePairs*> ep_metadata(devices.size(), nullptr);
        RETURN_IF_ERROR(hip_ep_factory_->CreateEp(hip_ep_factory_, devices.data(), ep_metadata.data(),
            devices.size(), session_options, logger, &ep));
        backend_ep_factory_ = hip_ep_factory_;
        return STATUS_OK;
    }

    OrtEpFactory* GetBackendFactory() const noexcept {
        return backend_ep_factory_;
    }

    // Telemetry collector exported by the active backend DLL, or null if that
    // backend contributes no backend-specific telemetry.
    [[nodiscard]] telemetry::GetBackendDataFn GetBackendTelemetryFn() const noexcept {
        return backend_get_telemetry_;
    }

    [[nodiscard]] telemetry::FileWriter& TelemetryWriter() noexcept { return telemetry_writer_; }

    [[nodiscard]] const char* GetVersion() const;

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
    telemetry::GetBackendDataFn backend_get_telemetry_{};
    telemetry::FileWriter telemetry_writer_;
    const Ort::Logger default_logger_{};

    std::string ep_name_;
    static constexpr std::string_view version_{"0.1.0"};

    typedef OrtStatus* (*ReleaseEpFactory_t)(OrtEpFactory*);
    typedef OrtStatus* (*CreateEpFactories_t)(const char*, const OrtApiBase*, const OrtLogger*, OrtEpFactory**, size_t, size_t*);

#ifdef USE_DML
    void* dml_backend_{};
    ReleaseEpFactory_t dml_release_ep_factory_{};

    OrtEpFactory* dml_ep_factory_{};
    telemetry::GetBackendDataFn dml_get_telemetry_{};
#endif

#ifdef USE_MIGRAPHX
    void* mgx_backend_{};
    ReleaseEpFactory_t mgx_release_ep_factory_{};

    OrtEpFactory* mgx_ep_factory_{};
    telemetry::GetBackendDataFn mgx_get_telemetry_{};
#endif

    void* hip_backend_{};
    ReleaseEpFactory_t hip_release_ep_factory_{};

    OrtEpFactory* hip_ep_factory_{};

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