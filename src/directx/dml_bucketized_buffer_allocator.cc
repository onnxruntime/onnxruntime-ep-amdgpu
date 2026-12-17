// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "dml_bucketized_buffer_allocator.h"

#include "common/ort_api_version.h"

#include <atomic>
#include <mutex>
#include <unordered_set>

namespace dml_ep {

namespace {
// Set once the registry has been destroyed at DLL unload; constant-initialized and trivially
// destructible so it stays valid for any allocation info released after static destruction.
std::atomic<bool> s_liveRegistryDestroyed{false};

struct LiveAllocationRegistry {
    std::mutex mutex;
    std::unordered_set<const void*> live;
    ~LiveAllocationRegistry() { s_liveRegistryDestroyed.store(true); }
};

LiveAllocationRegistry& GetLiveRegistry() {
    static LiveAllocationRegistry registry;
    return registry;
}
}  // namespace

void PluginDmlAllocationInfo::RegisterLive(const PluginDmlAllocationInfo* p) {
    auto& registry = GetLiveRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.live.insert(p);
}

void PluginDmlAllocationInfo::UnregisterLive(const PluginDmlAllocationInfo* p) {
    if (s_liveRegistryDestroyed.load()) return;
    auto& registry = GetLiveRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.live.erase(p);
}

bool PluginDmlAllocationInfo::IsLive(const void* p) {
    if (!p || s_liveRegistryDestroyed.load()) return false;
    auto& registry = GetLiveRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    return registry.live.count(p) != 0;
}

PluginDmlAllocationInfo::~PluginDmlAllocationInfo() {
    UnregisterLive(this);
    if (m_owner) {
        m_owner->FreeResource(this, m_pooledResourceId);
    }
}

DmlBucketizedBufferAllocator::~DmlBucketizedBufferAllocator() {
#ifdef PRINT_OUTSTANDING_ALLOCATIONS
    if (!m_outstandingAllocationsById.empty()) {
        printf("BucketizedBufferAllocator outstanding allocation indices:\n");
        for (auto& entry : m_outstandingAllocationsById) {
            printf("%u\n", static_cast<int>(entry.first));
        }
        printf("\n");
    }
#endif
}

DmlBucketizedBufferAllocator::DmlBucketizedBufferAllocator(
    const OrtMemoryInfo* memory_info,
    ID3D12Device* device,
    ExecutionContext* context,
    const D3D12_HEAP_PROPERTIES& heapProps,
    D3D12_HEAP_FLAGS heapFlags,
    D3D12_RESOURCE_FLAGS resourceFlags,
    D3D12_RESOURCE_STATES initialState,
    std::unique_ptr<DmlSubAllocator>&& subAllocator) 
    :
    OrtAllocator{NegotiatedOrtApiVersion()}
    , m_device(device)
    , m_heapProperties(heapProps)
    , m_heapFlags(heapFlags)
    , m_resourceFlags(resourceFlags)
    , m_initialState(initialState)
    , m_context(context)
    , m_subAllocator(std::move(subAllocator))
    , m_memoryInfo{memory_info}
{
    OrtAllocator::Alloc = [](OrtAllocator* this_, size_t size) -> void* {
        return reinterpret_cast<DmlBucketizedBufferAllocator*>(this_)->AllocImpl(size);
    };

    OrtAllocator::Free = [](OrtAllocator* this_, void* p) {
        reinterpret_cast<DmlBucketizedBufferAllocator*>(this_)->FreeImpl(p);
    };

    OrtAllocator::Info = [](const OrtAllocator* this_) -> const OrtMemoryInfo* {
        return reinterpret_cast<const DmlBucketizedBufferAllocator*>(this_)->m_memoryInfo;
    };

    OrtAllocator::Reserve = [](OrtAllocator* this_, size_t size) -> void* {
        // Reserve bypasses rounding/pooling if desired; here we just forward to AllocImpl.
        return reinterpret_cast<DmlBucketizedBufferAllocator*>(this_)->AllocImpl(size);
    };

    OrtAllocator::GetStats = nullptr;
    OrtAllocator::AllocOnStream = nullptr;
}

/*static*/ gsl::index DmlBucketizedBufferAllocator::GetBucketIndexFromSize(uint64_t size) {
    // Each bucket is twice as large as the previous one, in ascending order
    gsl::index index = static_cast<gsl::index>(ceil(log2(size)));

    // The smallest bucket is 2^n bytes large, where n = c_minResourceSizeExponent
    index = std::max<gsl::index>(index, c_minResourceSizeExponent);
    index -= c_minResourceSizeExponent;

    return index;
}

/*static*/ uint64_t DmlBucketizedBufferAllocator::GetBucketSizeFromIndex(gsl::index index) {
    return (1ull << (index + c_minResourceSizeExponent));
}

void* DmlBucketizedBufferAllocator::AllocImpl(size_t size) { return AllocImpl(size, m_defaultRoundingMode); }

void* DmlBucketizedBufferAllocator::AllocImpl(size_t size, AllocatorRoundingMode roundingMode) {
    // For some reason lotus likes requesting 0 bytes of memory
    size = std::max<size_t>(1, size);

    Microsoft::WRL::ComPtr<DmlResourceWrapper> resourceWrapper;
    uint64_t resourceId = 0;
    uint64_t bucketSize = 0;

    // Use a pooled resource if the size (post rounding, if requested) matches a bucket size
    if (roundingMode == AllocatorRoundingMode::Enabled ||
        size == GetBucketSizeFromIndex(GetBucketIndexFromSize(size))) {
        Bucket* bucket = nullptr;

        // Find the bucket for this allocation size
        gsl::index bucketIndex = GetBucketIndexFromSize(size);

        if (gsl::narrow_cast<gsl::index>(m_pool.size()) <= bucketIndex) {
            // Ensure there are sufficient buckets
            m_pool.resize(bucketIndex + 1);
        }

        bucket = &m_pool[bucketIndex];
        bucketSize = GetBucketSizeFromIndex(bucketIndex);

        if (bucket->resources.empty()) {
            // No more resources in this bucket - allocate a new one
            resourceWrapper = m_subAllocator->Alloc(gsl::narrow<size_t>(bucketSize));
            resourceId = ++m_currentResourceId;
        } else {
            // Retrieve a resource from the bucket
            resourceWrapper = std::move(bucket->resources.back().resource);
            resourceId = bucket->resources.back().resourceId;
            bucket->resources.pop_back();
        }
    } else {
        // The allocation will not be pooled.  Construct a new one
        bucketSize = (size + 3) & ~3;
        resourceWrapper = m_subAllocator->Alloc(gsl::narrow<size_t>(bucketSize));
        resourceId = ++m_currentResourceId;
    }

    Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> allocInfo =
        wil::MakeOrThrow<PluginDmlAllocationInfo>(this, ++m_currentAllocationId, resourceId, resourceWrapper.Get(), size);

#if _DEBUG
    m_outstandingAllocationsById[allocInfo->GetId()] = allocInfo.Get();
#endif

    return allocInfo.Detach();
}

ID3D12Resource* DmlBucketizedBufferAllocator::GetSharedTemporaryResource(uint64_t size) {
    if (!m_sharedTemporary || m_sharedTemporarySize < size) {
        if (m_sharedTemporary) {
            // Earlier dispatches may still be executing against the old buffer; keep it
            // alive until that work completes, then drop it before allocating the
            // replacement so the two are not both held by the allocator.
            if (!m_context->IsClosed()) {
                m_context->QueueReference(m_sharedTemporary->GetD3D12Resource());
            }
            m_sharedTemporary = nullptr;
            m_sharedTemporarySize = 0;
        }

        // Round up so that a run of slightly longer inputs does not reallocate each time.
        constexpr uint64_t granularity = c_sharedTemporaryResourceThreshold;
        const uint64_t rounded = (size + granularity - 1) / granularity * granularity;
        m_sharedTemporary = m_subAllocator->Alloc(gsl::narrow<size_t>(rounded));
        m_sharedTemporarySize = rounded;
    }

    return m_sharedTemporary->GetD3D12Resource();
}

void DmlBucketizedBufferAllocator::FreeImpl(void* p) {
    // Release Lotus's reference on the allocation.  The allocation
    // also inherits IUnknown, and once its final reference reaches zero
    // it will call FreeResource
    Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> allocInfo;
    allocInfo.Attach(static_cast<PluginDmlAllocationInfo*>(p));
}

void DmlBucketizedBufferAllocator::FreeResource(void* p, uint64_t pooledResourceId) {
    PluginDmlAllocationInfo* allocInfo = static_cast<PluginDmlAllocationInfo*>(p);

    if (allocInfo->GetOwner() != this) {
        // This allocation doesn't belong to this allocator!
        ORT_THROW_HR(E_INVALIDARG);
    }

    // Free the resource to the pool if its size matches a bucket size
    gsl::index bucketIndex = GetBucketIndexFromSize(allocInfo->GetRequestedSize());
    if (GetBucketSizeFromIndex(bucketIndex) == allocInfo->GetResource()->GetDesc().Width) {
        // Return the resource to the bucket
        Bucket* bucket = &m_pool[bucketIndex];

        Resource resource = {allocInfo->DetachResourceWrapper(), pooledResourceId};
        bucket->resources.push_back(resource);
    } else {
        if (!m_context->IsClosed()) {
            // Free the underlying allocation once queued work has completed.
            m_context->QueueReference(allocInfo->GetResource());
        }

        allocInfo->DetachResourceWrapper();
    }

#if _DEBUG
    m_outstandingAllocationsById.erase(allocInfo->GetId());
#endif

    // The allocation info is already destructing at this point
}


const PluginDmlAllocationInfo* DmlBucketizedBufferAllocator::DecodeDataHandle(const void* opaqueHandle) {
    if (opaqueHandle == nullptr) {
        // There is no memory allocated which needs to be decoded.
        ORT_THROW_HR(E_INVALIDARG);
    }
    const auto* allocInfo = static_cast<const PluginDmlAllocationInfo*>(opaqueHandle);
    return allocInfo;
}

void DmlBucketizedBufferAllocator::SetDefaultRoundingMode(AllocatorRoundingMode roundingMode)
{
    m_defaultRoundingMode = roundingMode;
}

}  // namespace dml_ep
