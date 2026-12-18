// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "dml_client.h"

#include "dml_execution_context.h"
#include "plugin_dml_AllocationInfo.h"
#include "DmlExecutionProvider/DmlSubAllocator.h"

namespace dml_ep {

class DmlSubAllocator;
class ExecutionContext;

// Implements a Lotus allocator for D3D12 heap buffers, using a bucket allocation strategy. The allocator
// maintains a set of fixed-size buckets, with each bucket containing one or more D3D12 buffers of that fixed size.
// All requested allocation sizes are rounded up to the nearest bucket size, which ensures minimal fragmentation
// while providing an upper bound on the amount of memory "wasted" with each allocation.
class DmlBucketizedBufferAllocator : public OrtAllocator {
public:
    ~DmlBucketizedBufferAllocator();

    // Constructs a BucketizedBufferAllocator which allocates D3D12 committed resources with the specified heap
    // properties, resource flags, and initial resource state.
    DmlBucketizedBufferAllocator(
        const OrtMemoryInfo* memory_info,
        ID3D12Device* device,
        ExecutionContext* context,
        const D3D12_HEAP_PROPERTIES& heapProps,
        D3D12_HEAP_FLAGS heapFlags,
        D3D12_RESOURCE_FLAGS resourceFlags,
        D3D12_RESOURCE_STATES initialState,
        std::unique_ptr<DmlSubAllocator>&& subAllocator);

    // Returns the information associated with an opaque allocation handle returned by IAllocator::Alloc.
    const PluginDmlAllocationInfo* DecodeDataHandle(const void* opaqueHandle);

    void SetDefaultRoundingMode(AllocatorRoundingMode roundingMode);

    void* AllocImpl(size_t size);
    void* AllocImpl(size_t size, AllocatorRoundingMode roundingMode);
    void FreeImpl(void* p);

    // Operator temporary resources at or above this size bypass the bucket pool and
    // use the single shared buffer returned by GetSharedTemporaryResource.
    static constexpr uint64_t c_sharedTemporaryResourceThreshold = 64ull * 1024 * 1024;

    // Returns a buffer of at least `size` bytes for use as an operator's temporary
    // resource. One buffer is shared by every dispatch (they execute in order on one
    // queue, and temporary contents do not outlive a dispatch) and it only grows.
    //
    // The bucket pool is a poor fit for large temporaries: it rounds each request up to
    // a power of two and keeps every bucket forever, so a fused graph whose temporary
    // scales with the input (an LLM prefill needs ~1.6 MB per prompt token) ends up
    // holding a 1 GB, 2 GB, 4 GB and 8 GB bucket at once after a few different prompt
    // lengths. That exceeds the VRAM budget of a 16 GB adapter and every later dispatch
    // pages. A single exact-size buffer holds only the largest temporary seen so far.
    ID3D12Resource* GetSharedTemporaryResource(uint64_t size);


private:
    static const uint32_t c_minResourceSizeExponent = 16; // 2^16 = 64KB

    // The pool consists of a number of buckets, and each bucket contains a number of resources of the same size.
    // The resources in each bucket are always sized as a power of two, and each bucket contains resources twice
    // as large as the previous bucket.
    struct Resource {
        Microsoft::WRL::ComPtr<DmlResourceWrapper> resource;
        uint64_t resourceId;
    };

    struct Bucket {
        std::vector<Resource> resources;
    };

    static gsl::index GetBucketIndexFromSize(uint64_t size);
    static uint64_t GetBucketSizeFromIndex(gsl::index index);

    friend class PluginDmlAllocationInfo;
    void FreeResource(void* p, uint64_t resourceId);

    Microsoft::WRL::ComPtr<ID3D12Device> m_device;
    D3D12_HEAP_PROPERTIES m_heapProperties;
    D3D12_HEAP_FLAGS m_heapFlags;
    D3D12_RESOURCE_FLAGS m_resourceFlags;
    D3D12_RESOURCE_STATES m_initialState;

    std::vector<Bucket> m_pool;

    Microsoft::WRL::ComPtr<DmlResourceWrapper> m_sharedTemporary;
    uint64_t m_sharedTemporarySize = 0;
    size_t m_currentAllocationId = 0;
    uint64_t m_currentResourceId = 0;

    // Unless specifically requested, allocation sizes are not rounded to enable pooling
    // until SetDefaultRoundingMode is called.  This should be done at completion of session
    // initialization.
    AllocatorRoundingMode m_defaultRoundingMode = AllocatorRoundingMode::Disabled;

    Microsoft::WRL::ComPtr<ExecutionContext> m_context;
    std::unique_ptr<DmlSubAllocator> m_subAllocator;
    const OrtMemoryInfo* m_memoryInfo{};

#ifndef NDEBUG
    // Useful for debugging; keeps track of all allocations that haven't been freed yet
    std::map<size_t, PluginDmlAllocationInfo*> m_outstandingAllocationsById;
#endif
};

}  // namespace dml_ep
