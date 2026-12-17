// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "dml_plugin_command_recorder.h"
#include "DmlExecutionProvider/CommandQueue.h"
#include "dml_bucketized_buffer_allocator.h"
#include "dml_perf_timer.h"
#include <cstdio>
#include <vector>
#include <d3d12sdklayers.h>  // ID3D12InfoQueue / D3D12_MESSAGE (debug-layer drain on device removal)

namespace dml_ep {

PluginDmlCommandRecorder::PluginDmlCommandRecorder(
    ID3D12Device* d3dDevice,
    IDMLDevice* dmlDevice,
    std::shared_ptr<CommandQueue> commandQueue)
    : m_queue(std::move(commandQueue)),
      m_d3dDevice(d3dDevice),
      m_dmlDevice(dmlDevice),
      // Sized to host transient per-op scratch AND persistent command-list-reuse
      // reservations in ONE heap, so reuse lists never force a descriptor-heap switch
      // against the recorder's per-op work. ~32 B/descriptor, so 65536 ~= 2 MB. On
      // overflow the pool spawns extra heaps (correct, but a reuse list landing there
      // reintroduces a switch), so this is set well above any realistic graph's need.
      m_descriptorPool(d3dDevice, 65536),
      m_commandAllocatorRing(d3dDevice, m_queue->GetType(), m_queue->GetCurrentCompletionEvent())
{
    ORT_THROW_IF_FAILED(dmlDevice->CreateOperatorInitializer(0, nullptr, IID_PPV_ARGS(&m_initializer)));
    ORT_THROW_IF_FAILED(dmlDevice->CreateCommandRecorder(IID_PPV_ARGS(&m_recorder)));
}

void PluginDmlCommandRecorder::SetAllocator(std::weak_ptr<DmlBucketizedBufferAllocator> allocator)
{
    m_bufferAllocator = allocator;
}

void PluginDmlCommandRecorder::InitializeOperator(
    IDMLCompiledOperator* op,
    const DML_BINDING_DESC& persistentResourceBinding,
    const DML_BINDING_DESC& inputArrayBinding)
{
    // Reset the initializer to reference the input operator.
    IDMLCompiledOperator* ops[] = { op };
    ORT_THROW_IF_FAILED(m_initializer->Reset(ARRAYSIZE(ops), ops));

    DML_BINDING_PROPERTIES initBindingProps = m_initializer->GetBindingProperties();

    const uint32_t numDescriptors = initBindingProps.RequiredDescriptorCount;
    DescriptorRange descriptorRange = m_descriptorPool.AllocDescriptors(
        numDescriptors,
        m_queue->GetNextCompletionEvent());

    // Create a binding table for initialization.
    DML_BINDING_TABLE_DESC bindingTableDesc = {};
    bindingTableDesc.Dispatchable = m_initializer.Get();
    bindingTableDesc.CPUDescriptorHandle = descriptorRange.cpuHandle;
    bindingTableDesc.GPUDescriptorHandle = descriptorRange.gpuHandle;
    bindingTableDesc.SizeInDescriptors = numDescriptors;

    Microsoft::WRL::ComPtr<IDMLBindingTable> bindingTable;
    ORT_THROW_IF_FAILED(m_dmlDevice->CreateBindingTable(&bindingTableDesc, IID_PPV_ARGS(&bindingTable)));

    // Create a temporary resource for initializing the op, if it's required.
    UINT64 temporaryResourceSize = initBindingProps.TemporaryResourceSize;
    if (temporaryResourceSize > 0)
    {
        auto allocator = m_bufferAllocator.lock();

        // Allocate and immediately free a temporary buffer. The buffer resource will still be
        // alive (managed by the pool); freeing allows the resource to be shared with other operators.
        void* tempResourceHandle = allocator->AllocImpl(static_cast<size_t>(temporaryResourceSize));
        if (!tempResourceHandle)
        {
            ORT_THROW_HR(E_OUTOFMEMORY);
        }

        ID3D12Resource* buffer = allocator->DecodeDataHandle(tempResourceHandle)->GetResource();
        allocator->FreeImpl(tempResourceHandle);

        // Bind the temporary resource.
        DML_BUFFER_BINDING bufferBinding = { buffer, 0, temporaryResourceSize };
        DML_BINDING_DESC bindingDesc = { DML_BINDING_TYPE_BUFFER, &bufferBinding };
        bindingTable->BindTemporaryResource(&bindingDesc);
    }

    // Bind inputs, if provided.
    if (inputArrayBinding.Type != DML_BINDING_TYPE_NONE)
    {
        // An operator with inputs to bind MUST use a BUFFER_ARRAY.
        bindingTable->BindInputs(1, &inputArrayBinding);
    }

    // Bind the persistent resource, which is an output of initialization.
    if (persistentResourceBinding.Type != DML_BINDING_TYPE_NONE)
    {
        // Persistent resources MUST be bound as buffers.
        bindingTable->BindOutputs(1, &persistentResourceBinding);
    }

    // Record the initialization work.
    SetDescriptorHeap(descriptorRange.heap);
    m_recorder->RecordDispatch(m_currentCommandList.Get(), m_initializer.Get(), bindingTable.Get());
    m_operationsRecordedInCurrentCommandList = true;

    // Barrier if there's an output (i.e. persistent resource), or if any temps are used.
    if ((persistentResourceBinding.Type != DML_BINDING_TYPE_NONE) ||
        (temporaryResourceSize > 0))
    {
        auto uav = CD3DX12_RESOURCE_BARRIER::UAV(nullptr);
        m_currentCommandList->ResourceBarrier(1, &uav);
    }
}

void PluginDmlCommandRecorder::ExecuteOperator(
    IDMLCompiledOperator* op,
    const DML_BINDING_DESC& persistentResourceBinding,
    gsl::span<const DML_BINDING_DESC> inputBindings,
    gsl::span<const DML_BINDING_DESC> outputBindings)
{
    DML_BINDING_PROPERTIES execBindingProps = op->GetBindingProperties();

#ifdef DML_PERF_PROFILE
    uint64_t _rec_t0 = PerfNowUs();
    uint64_t _rec_last = _rec_t0;
#endif

    const uint32_t numDescriptors = execBindingProps.RequiredDescriptorCount;
    DescriptorRange descriptorRange = m_descriptorPool.AllocDescriptors(
        numDescriptors,
        m_queue->GetNextCompletionEvent());

#ifdef DML_PERF_PROFILE
    { uint64_t _t = PerfNowUs(); PERF_TIMER_LOG("[PERF] Recorder::ExecuteOp descriptors(", numDescriptors, "): ", _t, " us (+", _t - _rec_last, ")\n"); _rec_last = _t; }
#endif

    // Create a binding table for execution.
    DML_BINDING_TABLE_DESC bindingTableDesc = {};
    bindingTableDesc.Dispatchable = op;
    bindingTableDesc.CPUDescriptorHandle = descriptorRange.cpuHandle;
    bindingTableDesc.GPUDescriptorHandle = descriptorRange.gpuHandle;
    bindingTableDesc.SizeInDescriptors = numDescriptors;

    Microsoft::WRL::ComPtr<IDMLBindingTable> bindingTable;
    ORT_THROW_IF_FAILED(m_dmlDevice->CreateBindingTable(&bindingTableDesc, IID_PPV_ARGS(&bindingTable)));

#ifdef DML_PERF_PROFILE
    { uint64_t _t = PerfNowUs(); PERF_TIMER_LOG("[PERF] Recorder::ExecuteOp bind_table: ", _t, " us (+", _t - _rec_last, ")\n"); _rec_last = _t; }
#endif

    // Create a temporary resource for executing the op, if it's required.
    UINT64 temporaryResourceSize = execBindingProps.TemporaryResourceSize;
    if (temporaryResourceSize > 0)
    {
        auto allocator = m_bufferAllocator.lock();

        ID3D12Resource* buffer = nullptr;
        if (temporaryResourceSize >= DmlBucketizedBufferAllocator::c_sharedTemporaryResourceThreshold)
        {
            // Large temporaries share one exact-size buffer instead of power-of-two pool buckets.
            buffer = allocator->GetSharedTemporaryResource(temporaryResourceSize);
            if (!buffer)
            {
                ORT_THROW_HR(E_OUTOFMEMORY);
            }
        }
        else
        {
            // Allocate and immediately free a temporary buffer. The buffer resource will still be
            // alive (managed by the pool); freeing allows the resource to be shared with other operators.
            void* tempResourceHandle = allocator->AllocImpl(static_cast<size_t>(temporaryResourceSize));
            if (!tempResourceHandle)
            {
                ORT_THROW_HR(E_OUTOFMEMORY);
            }

            buffer = allocator->DecodeDataHandle(tempResourceHandle)->GetResource();
            allocator->FreeImpl(tempResourceHandle);
        }

        // Bind the temporary resource.
        DML_BUFFER_BINDING bufferBinding = { buffer, 0, temporaryResourceSize };
        DML_BINDING_DESC bindingDesc = { DML_BINDING_TYPE_BUFFER, &bufferBinding };
        bindingTable->BindTemporaryResource(&bindingDesc);
    }

#ifdef DML_PERF_PROFILE
    { uint64_t _t = PerfNowUs(); PERF_TIMER_LOG("[PERF] Recorder::ExecuteOp temp_resource(", temporaryResourceSize, "): ", _t, " us (+", _t - _rec_last, ")\n"); _rec_last = _t; }
#endif

    if (persistentResourceBinding.Type != DML_BINDING_TYPE_NONE)
    {
        bindingTable->BindPersistentResource(&persistentResourceBinding);
    }

    bindingTable->BindInputs(gsl::narrow<uint32_t>(inputBindings.size()), inputBindings.data());
    bindingTable->BindOutputs(gsl::narrow<uint32_t>(outputBindings.size()), outputBindings.data());

    // Record the execution work.
    SetDescriptorHeap(descriptorRange.heap);
    m_recorder->RecordDispatch(m_currentCommandList.Get(), op, bindingTable.Get());
    m_operationsRecordedInCurrentCommandList = true;

#ifdef DML_PERF_PROFILE
    { uint64_t _t = PerfNowUs(); PERF_TIMER_LOG("[PERF] Recorder::ExecuteOp dispatch: ", _t, " us (+", _t - _rec_last, ", ", _t - _rec_t0, " total)\n"); }
#endif

    // Barrier all outputs.
#pragma warning(push)
#pragma warning(disable: 6387)
    auto uav = CD3DX12_RESOURCE_BARRIER::UAV(nullptr);
    m_currentCommandList->ResourceBarrier(1, &uav);
#pragma warning(pop)
}

void PluginDmlCommandRecorder::CopyBufferRegion(
    ID3D12Resource* dstBuffer,
    uint64_t dstOffset,
    ID3D12Resource* srcBuffer,
    uint64_t srcOffset,
    uint64_t byteCount)
{
    m_currentCommandList->CopyBufferRegion(dstBuffer, dstOffset, srcBuffer, srcOffset, byteCount);
    m_operationsRecordedInCurrentCommandList = true;
}

void PluginDmlCommandRecorder::FillBufferWithPattern(
    ID3D12Resource* dstBuffer,
    gsl::span<const std::byte> value /* Data type agnostic value, treated as raw bits */)
{
    // The fill pattern for ClearUnorderedAccessViewUint is 16 bytes.
    union
    {
        uint32_t integers[4];
        std::byte bytes[16];
    } fillPattern = {};

    if (!value.empty())
    {
        // Repeat the value multiple times into the pattern buffer.
        size_t valueIndex = 0;
        for (std::byte& p : fillPattern.bytes)
        {
            p = value[valueIndex++];
            valueIndex = (valueIndex == value.size()) ? 0 : valueIndex;
        }
    }
    // Else just leave fill pattern as zeroes.

    // Create a RAW buffer UAV over the resource.
    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};
    uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uavDesc.Format = DXGI_FORMAT_R32_TYPELESS;
    uavDesc.Buffer.NumElements = gsl::narrow<uint32_t>(dstBuffer->GetDesc().Width / sizeof(uint32_t));
    uavDesc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;

    const uint32_t neededDescriptorCount = 1;
    DescriptorRange descriptorRangeCpu = m_descriptorPool.AllocDescriptors(neededDescriptorCount, m_queue->GetNextCompletionEvent(), D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
    DescriptorRange descriptorRangeGpu = m_descriptorPool.AllocDescriptors(neededDescriptorCount, m_queue->GetNextCompletionEvent(), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
    m_d3dDevice->CreateUnorderedAccessView(dstBuffer, nullptr, &uavDesc, descriptorRangeCpu.cpuHandle);
    m_d3dDevice->CreateUnorderedAccessView(dstBuffer, nullptr, &uavDesc, descriptorRangeGpu.cpuHandle);

    SetDescriptorHeap(descriptorRangeGpu.heap);

    // Record a ClearUAV onto the command list.
    m_currentCommandList->ClearUnorderedAccessViewUint(
        descriptorRangeGpu.gpuHandle,
        descriptorRangeCpu.cpuHandle,
        dstBuffer,
        fillPattern.integers,
        0,
        nullptr);
    m_operationsRecordedInCurrentCommandList = true;

    // Barrier all outputs.
#pragma warning(push)
#pragma warning(disable: 6387)
    auto uav = CD3DX12_RESOURCE_BARRIER::UAV(nullptr);
    m_currentCommandList->ResourceBarrier(1, &uav);
#pragma warning(pop)
}

void PluginDmlCommandRecorder::ExecuteCommandList(
    ID3D12GraphicsCommandList* commandList,
    _Outptr_ ID3D12Fence** fence,
    _Out_ uint64_t* completionValue
    )
{
    if (!m_operationsRecordedInCurrentCommandList)
    {
        // The caller can re-use relevant resources after the next set of work to be
        // flushed has completed.  Its command list hasn't been executed yet, just batched.
        GpuEvent gpuEvent = m_queue->GetNextCompletionEvent();
        gpuEvent.fence.CopyTo(fence);
        *completionValue = gpuEvent.fenceValue;

        m_queue->ExecuteCommandLists(
        gsl::span<ID3D12CommandList*>(reinterpret_cast<ID3D12CommandList**>(&commandList), 1));

        // The fence value at which the current command allocator may be re-used will now be higher
        m_commandAllocatorRing.UpdateCurrentAllocatorCompletionEvent(m_queue->GetNextCompletionEvent());

        // Fail early if something horrifying happens. Mark device-removal (TDR) so the host can detect
        // and restart; a removed device is unrecoverable in-process.
        ThrowIfDeviceRemovedOrFailed(m_dmlDevice->GetDeviceRemovedReason());
        ThrowIfDeviceRemovedOrFailed(m_d3dDevice->GetDeviceRemovedReason());

        return;
    }

    // Remember the descriptor heap and apply it to the next command list.  This avoids unnecessarily setting it onto
    // the D3D object lazily at a point when the operation may not be parallelized with GPU work.
    auto heap = m_currentDescriptorHeap;

    // Execute work in the current command list plus provided command list while closing the recorder.
    CloseAndExecute(commandList);
    Open();

    // Reset the descriptor heap opportunistically per above comment
    SetDescriptorHeap(heap);

    GpuEvent gpuEvent = m_queue->GetCurrentCompletionEvent();
    gpuEvent.fence.CopyTo(fence);
    *completionValue = gpuEvent.fenceValue;
}

Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> PluginDmlCommandRecorder::GetCommandList()
{
    // Assume operations are added by the caller after this returns
    m_operationsRecordedInCurrentCommandList = true;
    return m_currentCommandList;
}

void PluginDmlCommandRecorder::ResourceBarrier(gsl::span<const D3D12_RESOURCE_BARRIER> barriers)
{
    m_currentCommandList->ResourceBarrier(gsl::narrow_cast<uint32_t>(barriers.size()), barriers.data());
    m_operationsRecordedInCurrentCommandList = true;
}

void PluginDmlCommandRecorder::AddUAVBarrier()
{
#pragma warning(suppress: 6387)
    auto barrier = CD3DX12_RESOURCE_BARRIER::UAV(nullptr);
    m_currentCommandList->ResourceBarrier(1, &barrier);
    m_operationsRecordedInCurrentCommandList = true;
}

void PluginDmlCommandRecorder::Open()
{
    ID3D12CommandAllocator* allocator = m_commandAllocatorRing.GetNextAllocator(m_queue->GetNextCompletionEvent());

    if (!m_cachedCommandList)
    {
        ORT_THROW_IF_FAILED(m_d3dDevice->CreateCommandList(
            0,
            m_queue->GetType(),
            allocator,
            nullptr,
            IID_PPV_ARGS(m_currentCommandList.ReleaseAndGetAddressOf())));
    }
    else
    {
        m_currentCommandList = m_cachedCommandList;
        m_cachedCommandList = nullptr;
        ORT_THROW_IF_FAILED(m_currentCommandList->Reset(allocator, nullptr));
    }
}

void PluginDmlCommandRecorder::CloseAndExecute()
{
    CloseAndExecute(nullptr);
}

void PluginDmlCommandRecorder::CloseAndExecute(_In_opt_ ID3D12GraphicsCommandList* commandList)
{
#ifdef DML_PERF_PROFILE
    uint64_t _cae_t0 = PerfNowUs();
#endif

    ORT_THROW_IF_FAILED(m_currentCommandList->Close());

#ifdef DML_PERF_PROFILE
    uint64_t _cae_t_close = PerfNowUs();
    PERF_TIMER_LOG("[PERF] CloseAndExecute cmd_list_close: ", _cae_t_close, " us (+", _cae_t_close - _cae_t0, ")\n");
#endif

    ID3D12GraphicsCommandList* commandListsToExecute[2] = {};
    uint32_t commandListsToExecuteCount = 0;

    if (m_operationsRecordedInCurrentCommandList)
    {
        commandListsToExecute[commandListsToExecuteCount++] = m_currentCommandList.Get();
    }

    if (commandList)
    {
        commandListsToExecute[commandListsToExecuteCount++] = commandList;
    }

    if (commandListsToExecuteCount > 0)
    {
        m_queue->ExecuteCommandLists(
                gsl::span<ID3D12CommandList*>(reinterpret_cast<ID3D12CommandList**>(commandListsToExecute), commandListsToExecuteCount));
    }

#ifdef DML_PERF_PROFILE
    uint64_t _cae_t_exec = PerfNowUs();
    PERF_TIMER_LOG("[PERF] CloseAndExecute ExecuteCommandLists(", commandListsToExecuteCount, "): ", _cae_t_exec, " us (+", _cae_t_exec - _cae_t_close, ")\n");
#endif

    m_cachedCommandList = m_currentCommandList;
    m_currentCommandList = nullptr;
    m_operationsRecordedInCurrentCommandList = false;

    // The descriptor heap must be set on the command list the next time it's opened.
    m_currentDescriptorHeap = nullptr;

    // Fail early if something horrifying happens. Capture the reason first so
    // logs distinguish suspended (887A0005) vs. hung (887A0006) vs. driver
    // fault (887A0001/887A0020) without a debugger. Behavior is unchanged: a
    // failed reason still throws.
    HRESULT dmlRemovedReason = m_dmlDevice->GetDeviceRemovedReason();
    HRESULT d3dRemovedReason = m_d3dDevice->GetDeviceRemovedReason();
#ifdef DML_PERF_PROFILE
    if (FAILED(dmlRemovedReason) || FAILED(d3dRemovedReason)) {
        char _reasonBuf[96];
        std::snprintf(_reasonBuf, sizeof(_reasonBuf),
            "[Recorder] DEVICE REMOVED: dmlReason=0x%08X d3dReason=0x%08X\n",
            static_cast<uint32_t>(dmlRemovedReason),
            static_cast<uint32_t>(d3dRemovedReason));
        PERF_TIMER_LOG(_reasonBuf);

        // Drain the DML debug-layer InfoQueue FIRST. dmlReason=0x887A0005
        // (DEVICE_REMOVED) with d3dReason=0 means the DML device reports removal while
        // the D3D device's own removed-reason is S_OK — a DML-side removal that DRED
        // (a D3D12 TDR mechanism) may NOT populate. But the DML debug layer, if armed
        // (DML_D3D12_DEBUG=1), queues a validation/error message into the SAME
        // ID3D12InfoQueue that DrainDmlDebugMessages reads — captured here before the
        // throw so the removal cause (bad binding / dispatch / shape) is logged.
        {
            Microsoft::WRL::ComPtr<ID3D12InfoQueue> info_queue;
            if (SUCCEEDED(m_d3dDevice->QueryInterface(IID_PPV_ARGS(info_queue.GetAddressOf())))) {
                UINT64 msg_count = info_queue->GetNumStoredMessages();
                char _iqBuf[96];
                std::snprintf(_iqBuf, sizeof(_iqBuf),
                    "[Recorder] D3D12InfoQueue on removal: %llu messages\n",
                    static_cast<unsigned long long>(msg_count));
                PERF_TIMER_LOG(_iqBuf);
                for (UINT64 mi = 0; mi < msg_count; ++mi) {
                    SIZE_T msg_len = 0;
                    if (FAILED(info_queue->GetMessage(mi, nullptr, &msg_len))) continue;
                    std::vector<uint8_t> buf(msg_len);
                    auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
                    if (FAILED(info_queue->GetMessage(mi, msg, &msg_len))) continue;
                    if (msg->pDescription) {
                        PERF_TIMER_LOG("[D3D12InfoQueue] ");
                        PERF_TIMER_LOG(msg->pDescription);
                        PERF_TIMER_LOG("\n");
                    }
                }
            } else {
                PERF_TIMER_LOG("[Recorder] D3D12InfoQueue unavailable (debug layer NOT armed — "
                               "DML_D3D12_DEBUG=1 not in effect this run)\n");
            }
        }

        // DRED post-mortem: if the debug layer + DRED were enabled (DML_D3D12_DEBUG=1,
        // see dml_factory.cc), the device exposes ID3D12DeviceRemovedExtendedData with
        // (1) an auto-breadcrumb chain — the GPU ops that executed, so the LAST
        // completed op before the hang localizes the culprit node — and (2) page-fault
        // info — the VA a shader accessed OOB → which buffer binding is undersized.
        Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedData> dred;
        HRESULT dredQi = m_d3dDevice->QueryInterface(IID_PPV_ARGS(dred.GetAddressOf()));
        if (FAILED(dredQi)) {
            PERF_TIMER_LOG("[DRED] unavailable: QI ID3D12DeviceRemovedExtendedData failed "
                           "(DRED not enabled — set DML_D3D12_DEBUG=1 before launch to arm it)\n");
        }
        if (SUCCEEDED(dredQi)) {
            D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT breadcrumbs{};
            HRESULT bcHr = dred->GetAutoBreadcrumbsOutput(&breadcrumbs);
            if (FAILED(bcHr) || !breadcrumbs.pHeadAutoBreadcrumbNode)
                PERF_TIMER_LOG("[DRED] no breadcrumbs (hr fail or empty — AutoBreadcrumbs not armed)\n");
            if (SUCCEEDED(bcHr)) {
                const auto* node = breadcrumbs.pHeadAutoBreadcrumbNode;
                int chain = 0;
                while (node && chain < 8) {
                    UINT last = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : 0;
                    char _bcBuf[256];
                    std::snprintf(_bcBuf, sizeof(_bcBuf),
                        "[DRED] breadcrumb node %d: cmdList='%ls' queue='%ls' opsCompleted=%u / total=%u\n",
                        chain,
                        node->pCommandListDebugNameW ? node->pCommandListDebugNameW : L"?",
                        node->pCommandQueueDebugNameW ? node->pCommandQueueDebugNameW : L"?",
                        last, node->BreadcrumbCount);
                    PERF_TIMER_LOG(_bcBuf);
                    // Dump the last few op types around the failure point.
                    UINT start = last > 4 ? last - 4 : 0;
                    UINT end = (last + 1 < node->BreadcrumbCount) ? last + 1 : node->BreadcrumbCount;
                    for (UINT i = start; i < end; ++i) {
                        char _opBuf[96];
                        std::snprintf(_opBuf, sizeof(_opBuf),
                            "[DRED]   op[%u] = %d%s\n", i,
                            static_cast<int>(node->pCommandHistory[i]),
                            (i == last ? "  <-- last completed before hang" : ""));
                        PERF_TIMER_LOG(_opBuf);
                    }
                    node = node->pNext;
                    ++chain;
                }
            }
            D3D12_DRED_PAGE_FAULT_OUTPUT page_fault{};
            HRESULT pfHr = dred->GetPageFaultAllocationOutput(&page_fault);
            if (FAILED(pfHr))
                PERF_TIMER_LOG("[DRED] no page-fault data (hr fail — PageFault not armed)\n");
            if (SUCCEEDED(pfHr)) {
                char _pfBuf[128];
                std::snprintf(_pfBuf, sizeof(_pfBuf),
                    "[DRED] PAGE FAULT VA=0x%016llX (0 = no page fault; hang is likely a bad "
                    "dispatch/shader-loop, not OOB)\n",
                    static_cast<unsigned long long>(page_fault.PageFaultVA));
                PERF_TIMER_LOG(_pfBuf);
                for (const auto* alloc = page_fault.pHeadExistingAllocationNode; alloc; alloc = alloc->pNext) {
                    char _alBuf[192];
                    std::snprintf(_alBuf, sizeof(_alBuf),
                        "[DRED]   existing-alloc '%ls' type=%d\n",
                        alloc->ObjectNameW ? alloc->ObjectNameW : L"?",
                        static_cast<int>(alloc->AllocationType));
                    PERF_TIMER_LOG(_alBuf);
                }
                for (const auto* alloc = page_fault.pHeadRecentFreedAllocationNode; alloc; alloc = alloc->pNext) {
                    char _alBuf[192];
                    std::snprintf(_alBuf, sizeof(_alBuf),
                        "[DRED]   recently-freed-alloc '%ls' type=%d\n",
                        alloc->ObjectNameW ? alloc->ObjectNameW : L"?",
                        static_cast<int>(alloc->AllocationType));
                    PERF_TIMER_LOG(_alBuf);
                }
            }
        }
    }
#endif
    // Emit the stable DIRECTX_DEVICE_REMOVED_MARKER (via ThrowIfDeviceRemovedOrFailed) so the host can
    // detect a TDR from the error message and restart — a removed device cannot be recovered in-process.
    ThrowIfDeviceRemovedOrFailed(dmlRemovedReason);
    ThrowIfDeviceRemovedOrFailed(d3dRemovedReason);

#ifdef DML_PERF_PROFILE
    { uint64_t _t = PerfNowUs(); PERF_TIMER_LOG("[PERF] CloseAndExecute TOTAL: ", _t, " us (+", _t - _cae_t0, " total)\n"); }
#endif
}

void PluginDmlCommandRecorder::SetDescriptorHeap(ID3D12DescriptorHeap* descriptorHeap)
{
    if (descriptorHeap != nullptr && descriptorHeap != m_currentDescriptorHeap)
    {
        m_currentDescriptorHeap = descriptorHeap;

        ID3D12DescriptorHeap* descriptorHeaps[] = { descriptorHeap };
        m_currentCommandList->SetDescriptorHeaps(ARRAYSIZE(descriptorHeaps), descriptorHeaps);
    }
}
}  // namespace dml_ep