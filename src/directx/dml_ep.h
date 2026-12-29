// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include "dml_client.h"
#include "ep_fusion_manager.h"

#include "ort_node_adapter.h"
#include "dml_common.h"
#include "DmlExecutionProvider/inc/IWinmlExecutionProvider.h"
#include "dml_execution_provider.h"
#include "core/graph/ep_api_types.h"
#include "dml_abi_kernel.h"
#include "DmlExecutionProvider/DmlReusedCommandListState.h"
#include "dml_data_transfer.h"
#include "core/graph/node_arg.h"
#include "core/framework/kernel_registry.h"

namespace dml_ep {

class DMLDataTransfer;

// Runs the Tier-0 shape-resolution + partition-claiming phases of GetCapabilityImpl.
// Defined file-locally in dml_ep.cc; needs access to the plugin's private kernel-support
// helpers and the m_tier0*/m_resolvedShapes/m_dynamicShapePrepChains members.
class TierZeroPartitioner;

class ExecutionProviderPlugin
    : public OrtEp
    , public ApiPtrs
{
    friend class TierZeroPartitioner;
public:
    // Owned CPU-preferred shape-math chain feeding a dynamic partition's boundary
    // inputs (public so the file-scope CaptureShapePrepChain helper can build it).
    // See the m_dynamicShapePrepChains member.
    struct ShapePrepChain {
        std::vector<DeferredNode> nodes;          // owned, topological
        std::vector<std::string>  root_inputs;    // real graph inputs the chain roots at
        std::unordered_map<std::string, std::vector<int64_t>> initializers;  // int consts the chain consumes
    };

    ExecutionProviderPlugin(
        const ApiPtrs& api_ptrs,
        std::string_view name,
        ID3D12Device* d3d12_device,
        IDMLDevice* dml_device,
        Microsoft::WRL::ComPtr<ExecutionContext> executionContext,
        // Factory-owned holder for the shared host-accessible allocator (nullptr = per-EP legacy).
        std::shared_ptr<DmlHostAccessibleAllocator>* factoryHostAllocHolder = nullptr,
        // Opt-in for host-accessible (CUSTOM/L0) decode inputs (ep.directml.enable_host_accessible).
        bool enableHostAccessible = false,
        // Opt-in for runtime (deferred, dynamic-shape) graph fusion (ep.directml.enable_graph_capture).
        // Selects the ORT-style runtime fusion path over static fusion (see GetCapabilityImpl).
        bool enableGraphCapture = false,
        // EPContext generation: when ORT drives a compile-and-dump pass (ep.context_enable=1),
        // emit an EPContext node embedding the serialized DML graph (WebNN no-recompile path).
        bool enableEpContext = false,
        // compile-only / virtual device (Track-2 AOT): device-less serialize-only generate.
        // The EP is created with no D3D12/DML device; CompileImpl serializes the graph IR only.
        bool compileOnly = false,
        // Device id for the GPU memory infos (ep.directml.memory_device_id).
        int memoryDeviceId = 0);

    ~ExecutionProviderPlugin();

    std::shared_ptr<PluginDmlExecutionProviderImpl> GetInternalExecutionProvider();
    bool IsGetCapabilityCompleted();

    DMLDataTransfer* GetDataTransfer();

    void Flush() const;

    bool GraphCaptureEnabled() const noexcept;

private:
    // State passed as kernel_create_func_state — holds information needed for kernel creation
    // stored in a long-lived vector owned by the ExecutionProviderPlugin.
    struct KernelCreateFuncState {
        const OrtApi* ort_api_ptr = nullptr;
        std::string operator_name;  // For excluding operators from ABI-safe path

        // TRY ABI-SAFE PATH FIRST
        IMLOperatorKernelFactory* kernel_factory = nullptr;
        IMLOperatorShapeInferrer* shape_inferrer = nullptr;
        const AttributeMap* default_attributes = nullptr;
        std::vector<uint32_t> required_constant_cpu_inputs;
        bool requires_input_shapes_at_creation = false;
        bool requires_output_shapes_at_creation = false;
        bool is_internal_operator = false;  // For resource state transitions (MemcpyToHost/FromHost)
        std::vector<std::string> tensor_attribute_names;  // Tensor-typed ONNX attribute names (e.g., ConstantOfShape's "value")
        const PluginDmlExecutionProviderImpl* dml_execution_provider = nullptr;
        ExecutionProviderPlugin* ep_plugin = nullptr;  // For m_graphInitializerMap access during constant resolution
        std::string ep_name;  // Runtime EP name, propagated to DmlKernelCreationState and DmlAbiKernel
    };

    struct OrtKernelDefDeleter {
        const OrtEpApi* ep_api = nullptr;
        void operator()(OrtKernelDef* d) const {
            if (d && ep_api)
                ep_api->ReleaseKernelDef(d);
        }
    };
    using UniqueOrtKernelDef = std::unique_ptr<OrtKernelDef, OrtKernelDefDeleter>;

    struct OrtKernelRegistryDeleter {
        const OrtEpApi* ep_api = nullptr;
        void operator()(OrtKernelRegistry* r) const {
            if (r && ep_api)
                ep_api->ReleaseKernelRegistry(r);
        }
    };
    using UniqueOrtKernelRegistry = std::unique_ptr<OrtKernelRegistry, OrtKernelRegistryDeleter>;


    static const char* ORT_API_CALL GetNameImpl(const OrtEp* this_ptr) noexcept;

    static OrtStatus* ORT_API_CALL GetCapabilityImpl(
        OrtEp* this_ptr,
        const OrtGraph* graph,
        OrtEpGraphSupportInfo* graph_support_info) noexcept;

    static OrtStatus* ORT_API_CALL CompileImpl(
        _In_ OrtEp* this_ptr,
        _In_ const OrtGraph** graphs,
        _In_ const OrtNode** fused_nodes,
        _In_ size_t count,
        _Out_writes_all_(count) OrtNodeComputeInfo** node_compute_infos,
        _Out_writes_(count) OrtNode** ep_context_nodes) noexcept;

    static void ORT_API_CALL ReleaseNodeComputeInfosImpl(
        OrtEp* this_ptr,
        OrtNodeComputeInfo** node_compute_infos,
        size_t num_node_compute_infos) noexcept;

    static OrtStatus* ORT_API_CALL GetPreferredDataLayoutImpl(
        _In_ OrtEp* this_ptr,
        _Out_ OrtEpDataLayout* preferred_data_layout) noexcept;

    static OrtStatus* ORT_API_CALL ShouldConvertDataLayoutForOpImpl(
        _In_ OrtEp* this_ptr,
        _In_z_ const char* domain,
        _In_z_ const char* op_type,
        OrtEpDataLayout target_data_layout,
        _Out_ int* should_convert) noexcept;

    static OrtStatus* ORT_API_CALL SetDynamicOptionsImpl(
        _In_ OrtEp* this_ptr,
        const char* const* option_keys,
        const char* const* option_values,
        size_t num_options) noexcept;

    static OrtStatus* ORT_API_CALL OnRunStartImpl(
        _In_ OrtEp* this_ptr,
        const OrtRunOptions* run_options) noexcept;

    static OrtStatus* ORT_API_CALL OnRunEndImpl(
        _In_ OrtEp* this_ptr,
        const OrtRunOptions* run_options,
        bool sync_stream) noexcept;

    static OrtStatus* ORT_API_CALL CreateAllocatorImpl(
        _In_ OrtEp* this_ptr,
        const OrtMemoryInfo* memory_info,
        OrtAllocator** allocator) noexcept;

    static OrtStatus* ORT_API_CALL CreateSyncStreamForDeviceImpl(
        _In_ OrtEp* this_ptr,
        _In_ const OrtMemoryDevice* memory_device,
        _Outptr_ OrtSyncStreamImpl** stream) noexcept;

    static const char* ORT_API_CALL GetCompiledModelCompatibilityInfoImpl(
        _In_ OrtEp* this_ptr,
        _In_ const OrtGraph* graph) noexcept;

    static OrtStatus* ORT_API_CALL GetKernelRegistryImpl(
        _In_ OrtEp* this_ptr,
        _Outptr_ const OrtKernelRegistry** kernel_registry) noexcept;

    static OrtStatus* ORT_API_CALL IsConcurrentRunSupportedImpl(
        _In_ OrtEp* this_ptr,
        _Out_ bool* is_supported) noexcept;

    static OrtStatus* ORT_API_CALL OnSessionInitializationEndImpl(_In_ OrtEp* this_ptr) noexcept;

    static OrtStatus* DmlKernelCreateFuncAdapter(void* kernel_create_func_state, const OrtKernelInfo* info,
                                                              OrtKernelImpl** kernel_out) noexcept;

    // Run a node's own registered shape inferrer at partition time, fed from fixpoint-
    // resolved input shapes (ABI-safe, no OrtKernelInfo). Returns per-output concrete
    // dims, or nullopt ("could not compute"). The result is guaranteed == the kernel's
    // own output shape because it uses the SAME inferrer.
    static std::optional<std::vector<std::vector<int64_t>>> InferNodeOutputShapes(
        ExecutionProviderPlugin* ep,
        const OrtNode* node,
        const std::unordered_map<std::string, std::vector<int64_t>>& resolved_shapes);

    uint32_t GetSupportedDeviceDataTypeMask() const;
    std::unordered_set<size_t> GetCpuPreferredNodes(const OrtGraph* graph, OrtEpGraphSupportInfo* graph_support_info, gsl::span<const OrtNode*> tentative_nodes);

    // Tier-2 pattern fusion + per-op (Tier-1) single-node fallback for every node not
    // already claimed by a Tier-0 partition. Runs ApplyFusions (excluding CPU-preferred
    // and excludedNodeIds), then adds each remaining DML-supported node as a single node.
    // excludedNodeIds is the set of Tier-0-claimed node ids (empty when no Tier-0
    // partition was claimed).
    void ApplyTier2FusionAndPerOpFallback(
        const OrtGraph* graph,
        OrtEpGraphSupportInfo* graph_support_info,
        const std::vector<const OrtNode*>& nodesInTopologicalOrder,
        const std::unordered_set<size_t>& cpuPreferredNodes,
        const std::unordered_set<size_t>& excludedNodeIds,
        uint32_t deviceDataTypeMask);

    bool IsCpuAllocator(const OrtMemoryInfo* memory_info);
    bool IsGpuAllocator(const OrtMemoryInfo* memory_info);
    bool IsCustomOpShader(const OrtNodeAdapter& adapter);
    bool IsCpuOnDmlOperator(const OrtNodeAdapter& adapter);
    bool IsDmlSequenceOperator(const OrtNodeAdapter& adapter);
    bool IsSmallInitializer(const OrtGraph* graph, const OrtValueInfo* valueInfo);

    bool IsNodeSupportedByDml(
        const OrtNode* node,
        OrtEpGraphSupportInfo* graph_support_info,
        uint32_t supportedDeviceDataTypeMask);

    bool DoesNodeContainSupportedDataTypes(
        const OrtNode* node,
        const InternalRegistrationInfo* regInfo,
        uint32_t supportedDeviceDataTypeMask, // Each bit corresponds to each DML_TENSOR_DATA_TYPE.
        bool native16BitShaderOpsSupported);

    bool TryGetTensorDataType(
        const onnxruntime::NodeArg& nodeArg,
        _Out_ MLOperatorEdgeType* edgeType,
        _Out_ MLOperatorTensorDataType* onnxElementType);

    OrtStatus* ConvertKernelRegistryToOrtKernelRegistry();

    ONNXTensorElementDataType GetElementTypeFromMLDataType(onnxruntime::MLDataType);

    std::string name_{};
    const OrtLogger* logger_;

    const std::string vendor_{"AMD"};
    static constexpr uint32_t vendor_id_{0x1002};
    const std::string ep_version_{"0.1.0"};

    Microsoft::WRL::ComPtr<ID3D12Device> d3d12_device;
    Microsoft::WRL::ComPtr<IDMLDevice> m_dmlDevice;
    Microsoft::WRL::ComPtr<ExecutionContext> m_context;

    std::unordered_map<int, std::vector<std::unique_ptr<DmlReusedCommandListState>>> m_capturedGraphs;
    std::shared_ptr<onnxruntime::KernelRegistry> m_kernelRegistry;
    UniqueOrtKernelRegistry kernel_registry_;
    std::shared_ptr<const InternalRegistrationInfoMap> m_internalRegInfoMap;

    KernelCreateFuncState m_kernelCreateFuncStateTemplate;
    std::vector<std::unique_ptr<KernelCreateFuncState>> m_kernelCreateFuncStates;
    std::unordered_map<std::string, KernelCreateFuncState*> m_kernelCreateFuncStateByOpName;
    std::vector<UniqueOrtKernelDef> m_ortKernelDefs;

    // Flat map of all graph initializers by name, built once at GetCapabilityImpl time.
    // OrtValue* lifetime is valid for the session lifetime. Used as a fallback constant
    // source in DmlKernelCreateFuncAdapter when KernelInfoGetConstantInput_tensor misses.
    std::unordered_map<std::string, const OrtValue*> m_graphInitializerMap;

    // Anchor index owns the IFusionRule objects whose raw pointers are stored
    // in FusionMatch.rule — must outlive m_fusionMap.
    EpFusionManager::AnchorIndex m_anchorIndex;

    // Pattern match results from GetCapabilityImpl, consumed by CompileImpl.
    // Keyed by hash of sorted node IDs for O(1) lookup in CompileFusion.
    FusionMatchMap m_fusionMap;

    // Tier-0 multi-partition graph fusion: populated during GetCapabilityImpl when
    // all graph inputs are static-shaped. Each entry is the hash of one claimed
    // DML partition (sorted node IDs). CompileImpl routes to FullGraphFusion::Compile
    // when a subgraph hash matches any entry. Empty means no Tier-0 partitions were
    // claimed (all fall through to Tier-2/1).
    std::unordered_set<size_t>   m_tier0GroupHashes;

    // Runtime-fusion (deferred-compile) partitions claimed shape-blind during
    // GetCapabilityImpl's Phase-4, ONLY when DML_RUNTIME_FUSION=1. Disjoint from
    // m_tier0GroupHashes (static Tier-0) so the two paths never overlap: a subgraph
    // hash matching here routes to FullGraphFusion::CompileDeferred (snapshot +
    // compile-at-first-Compute) instead of the static Compile. Empty when the env
    // gate is off, in which case only the static path runs.
    std::unordered_set<size_t>   m_tier0DynamicGroupHashes;

    // Shapes resolved during GetCapabilityImpl for tensors ORT left dynamic
    // (e.g. Upsample outputs). Keyed by tensor name. Passed into Compile so
    // BuildSubgraphInfo can seed value_shapes for translators.
    std::unordered_map<std::string, std::vector<int64_t>> m_resolvedShapes;

    // CPU-preferred shape-math nodes (Shape/Concat/Gather/...) that feed a dynamic
    // partition's BOUNDARY inputs, captured during GetCapabilityImpl (where they
    // are visible in the full graph) keyed by the partition's node-id hash. At
    // first Compute they are constant-folded from concrete runtime dims to recover
    // data-dependent reshape targets (e.g. pos_ids). Retrieved by CompileDeferred
    // via the same hash. (ShapePrepChain is declared in the public section above.)
    std::unordered_map<size_t, ShapePrepChain> m_dynamicShapePrepChains;

    bool m_native16BitShaderOpsSupported = false;
    bool m_isMcdmDevice = false;
    bool m_areCustomHeapsSupported = false;
    bool m_areMetacommandsEnabled = true;
    bool m_graphCaptured = false;
    bool m_graphCaptureEnabled = false;
    bool m_isGetCapabilityCompleted = false;
    bool m_closed = false;
    bool m_sessionInitialized = false;
    bool m_cpuSyncSpinningEnabled = false;
    bool m_memoryArenaDisabled = false;
    bool m_epContextEnable = false;  // ep.context_enable: emit EPContext nodes in CompileImpl
    bool m_compileOnly = false;      // ep.directml.compile_only: device-less serialize-only generate (AOT)

    int m_currentGraphAnnotationId = 0;
    std::unordered_set<int> m_graphCapturingDone;

    std::shared_ptr<PluginDmlExecutionProviderImpl> m_executionProvider;
    std::unique_ptr<DMLDataTransfer> m_dataTransfer;
    static constexpr std::chrono::milliseconds m_batchFlushInterval = std::chrono::milliseconds(10);

    int64_t kSmallInitializerThreshold = 100;
};

}  // namespace dml_ep
