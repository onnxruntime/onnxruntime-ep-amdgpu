// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "dml_client.h"

#include "dml_data_transfer.h"
#include "dml_ep.h"
#include "dml_host_accessible_allocator.h"
#include "cpu_allocator.h"

#include <memory>
#include <mutex>
#include <unordered_map>

namespace dml_ep {

class ProviderFactory : public OrtEpFactory, public ApiPtrs
{
public:
    ProviderFactory(const ApiPtrs& api_ptrs, std::string_view ep_name, const Ort::Logger& default_logger);
    ~ProviderFactory() = default;

    const Ort::Logger& default_logger_;

private:
    static const char* ORT_API_CALL GetNameImpl(const OrtEpFactory* this_ptr) noexcept;

    static const char* ORT_API_CALL GetVendorImpl(const OrtEpFactory* this_ptr) noexcept;
    static uint32_t ORT_API_CALL GetVendorIdImpl(const OrtEpFactory* this_ptr) noexcept;

    static const char* ORT_API_CALL GetVersionImpl(const OrtEpFactory* this_ptr) noexcept;

    Ort::Status GetSupportedDevices(const std::vector<Ort::ConstHardwareDevice>& devices,
        const gsl::span<OrtEpDevice*>& ep_devices, size_t& num_ep_devices) noexcept;

    static OrtStatus* ORT_API_CALL CreateEpImpl(OrtEpFactory* this_ptr,
                                                const OrtHardwareDevice* const* devices,
                                                const OrtKeyValuePairs* const* ep_metadata,
                                                size_t num_devices,
                                                const OrtSessionOptions* session_options,
                                                const OrtLogger* logger,
                                                OrtEp** ep) noexcept;

    static void ORT_API_CALL ReleaseEpImpl(OrtEpFactory* /*this_ptr*/, OrtEp* ep) noexcept;

    static OrtStatus* ORT_API_CALL CreateAllocatorImpl(OrtEpFactory* this_ptr,
                                                       const OrtMemoryInfo* memory_info,
                                                       const OrtKeyValuePairs* /*allocator_options*/,
                                                       OrtAllocator** allocator) noexcept;

    static void ORT_API_CALL ReleaseAllocatorImpl(OrtEpFactory* /*this*/, OrtAllocator* allocator) noexcept;

    static OrtStatus* ORT_API_CALL CreateDataTransferImpl(OrtEpFactory* this_ptr,
                                                          OrtDataTransferImpl** data_transfer) noexcept;

    static bool ORT_API_CALL IsStreamAwareImpl(const OrtEpFactory* this_ptr) noexcept;

    static OrtStatus* ORT_API_CALL CreateSyncStreamForDeviceImpl(OrtEpFactory* this_ptr,
                                                                 const OrtMemoryDevice* memory_device,
                                                                 const OrtKeyValuePairs* stream_options,
                                                                 OrtSyncStreamImpl** stream) noexcept;

    static OrtStatus* ORT_API_CALL CreateExternalResourceImporterForDeviceImpl(
        OrtEpFactory* this_ptr, const OrtEpDevice* ep_device, OrtExternalResourceImporterImpl** out_importer) noexcept;

    static OrtStatus* ORT_API_CALL GetHardwareDeviceIncompatibilityDetailsImpl(
        OrtEpFactory* this_ptr, const OrtHardwareDevice* hw, OrtDeviceEpIncompatibilityDetails* details) noexcept;

    static OrtStatus* ORT_API_CALL GetNumCustomOpDomainsImpl(OrtEpFactory* this_ptr,
                                                             _Out_ size_t* num_domains) noexcept;

    static OrtStatus* ORT_API_CALL GetCustomOpDomainsImpl(OrtEpFactory* this_ptr,
                                                          _Outptr_result_maybenull_ OrtCustomOpDomain** domains,
                                                          _Out_ size_t num_domains) noexcept;

    // Create the D3D12 device. When `requested_luid` is non-null (ORT selected a specific device for
    // this EP) the adapter whose InstanceLuid matches is used; otherwise the preferred adapter
    // (discrete over integrated, then most dedicated VRAM).
    Microsoft::WRL::ComPtr<ID3D12Device> CreateD3d12Device(const LUID* requested_luid = nullptr);
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> CreateCommandQueue(const Microsoft::WRL::ComPtr<ID3D12Device>& device);
    Microsoft::WRL::ComPtr<IDMLDevice> CreateDMLDevice(const Microsoft::WRL::ComPtr<ID3D12Device>& device);
    bool IsCpuAllocator(const OrtMemoryInfo* memory_info);
    bool IsGpuAllocator(const OrtMemoryInfo* memory_info);
    std::vector<Microsoft::WRL::ComPtr<IDXCoreAdapter>> GetAdapters();
    void CreateD3DDeviceFromAdapter(IDXCoreAdapter* adapter, Microsoft::WRL::ComPtr<ID3D12Device>& device);

    std::string ep_name_{};
    const std::string ep_version_{"0.1.0"};

    Ort::MemoryInfo bucketized_buffer_memory_info_;
    Ort::MemoryInfo cpu_input_allocator_;

    Microsoft::WRL::ComPtr<ID3D12Device> d3d12_device;

    // Factory-scoped host-accessible (CUSTOM/L0) allocator — shared across ALL EP instances so the
    // decode-input allocation map is single. GPU-KV makes OGA create 2 sessions (dummy-allocator +
    // real) -> 2 EPs; a per-EP host-accessible allocator gave 2 maps, so a position_ids pointer
    // allocated in one EP MISSed in the executing EP's map (Reshape E_INVALIDARG). One factory-owned
    // instance (built on the shared d3d12_device) fixes it, mirroring the MIGraphX pinned allocator.
    std::shared_ptr<DmlHostAccessibleAllocator> host_accessible_allocator_;

    // Passthrough CPU allocators served by CreateAllocatorImpl, one per OrtMemoryInfo*. Owned by the
    // factory because ReleaseAllocatorImpl is a no-op.
    OrtAllocator* GetFallbackCpuAllocator(const OrtMemoryInfo* memory_info) {
        std::lock_guard<std::mutex> lock(fallback_cpu_allocators_mutex_);
        auto& slot = fallback_cpu_allocators_[memory_info];
        if (!slot) slot = std::make_unique<CpuAllocator>(memory_info);
        return slot.get();
    }
    std::mutex fallback_cpu_allocators_mutex_;
    std::unordered_map<const OrtMemoryInfo*, std::unique_ptr<CpuAllocator>> fallback_cpu_allocators_;

    std::unique_ptr<ExecutionProviderPlugin> m_ep;
    ExecutionProviderPlugin* m_ep_raw = nullptr; // non-owning observer pointer
    std::unique_ptr<DMLDataTransfer> dml_data_transfer_implementation; // factory-owned, shared across sessions
};


}  // namespace dml_ep
