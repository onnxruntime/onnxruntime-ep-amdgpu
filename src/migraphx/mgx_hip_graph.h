// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <migraphx/migraphx.hpp>

#include "mgx_ep.h"

namespace mgx_ep {

// Dynamic-batch bucketing context for a single Compute call.  When active, the
// program is compiled/replayed at target_batch (a compiled bucket >= the request)
// and inputs/outputs are padded up / sliced down on the batch axis (axis 0).
struct DynamicBatchContext {
    bool active{false};
    std::size_t requested_batch{0};
    std::size_t target_batch{0};
};

// Static sequence-length padding context for a single Compute call.  When active,
// named inputs are padded up on their token axis to target_len and named outputs
// are sliced back down to real_len -- the seq-axis analogue of DynamicBatchContext.
// This makes a varying prefill length compile the program only once.  Only prefill
// is padded: a call is padded iff the named input's token-axis extent is in
// (1, target_len); decode (extent == 1) is never padded.
struct StaticSeqContext {
    bool active{false};
    std::size_t real_len{0};    // actual prefill token count this call
    std::size_t target_len{0};  // padded token-axis length (== static_pad_seq_len)
    const Map<int>* input_axes{nullptr};   // input param name -> token axis
    // Output token axes are resolved per bound output at bind time
    // (StagingBindResult::bound_output_seq_axis).
};

// Parse the output index from a MIGraphX output parameter name ("#output_0").
// Returns -1 if the name is not an output parameter.
int ComputeOutputIndex(std::string_view name);

// Batch of the bucket `shape_key` runs a symbolic-batch program at, or 0 when the key is not
// a symbolic-batch bucket.
std::size_t SymbolicBatchFor(const ComputeState& cs, ShapeKey shape_key);

// The shape a parameter is bound with for a bucket of `batch` rows: a symbolic-batch
// program's dynamic input becomes {batch, <its non-batch dims>}.  Every other shape, and
// every shape when batch is 0, is returned unchanged.
migraphx::shape BucketParamShape(const ComputeState& cs, std::string_view name,
    const migraphx::shape& shape, std::size_t batch);

// Map MIGraphX #output_N onto the ORT fused-node GetOutput slot.  The compiled
// program keeps N as its parameter index; only the ORT hook is remapped.
inline std::size_t OrtIndexForMgxOutput(const std::vector<std::size_t>& mgx_to_ort,
    std::size_t mgx_index)
{
    if (mgx_to_ort.empty()) {
        return mgx_index;
    }
    if (mgx_index >= mgx_to_ort.size()) {
        throw std::runtime_error("MIGraphX output index exceeds ORT remap table");
    }
    return mgx_to_ort[mgx_index];
}

// ── Scratch buffer management ────────────────────────────────────────────────
// MIGraphX programs expose a "scratch" parameter.  If the EP doesn't bind it,
// MIGraphX uses its internal arena whose contents persist across runs and bleed
// into captured hipGraph kernels that read scratch before writing.  Owning the
// buffer lets us zero it to a deterministic baseline before capture/replay.

struct ScratchBindInfo {
    void* ptr{nullptr};
    migraphx::shape shape{};
};

// Ensure an EP-owned scratch buffer exists (and is large enough) for shape_key.
// Scans the program parameters for a "scratch" entry; freshly allocated buffers
// are zeroed while existing buffers are left as-is (callers zero them via
// ZeroScratchFor immediately before use).  Returns std::nullopt when the program
// has no "scratch" parameter.
std::optional<ScratchBindInfo> GetOrAllocScratch(ComputeState& cs,
    const migraphx::program_parameter_shapes& param_shapes,
    ShapeKey shape_key, hipStream_t stream);

// Same as GetOrAllocScratch but reads scratch presence + shape from the (already
// populated) DirectBindCache, so it skips the per-call scan over all program
// parameter names.  Also caches the resolved scratch_bufs slot on the dbc so later
// calls skip the map lookup entirely.  Returns std::nullopt when dbc.has_scratch is false.
std::optional<ScratchBindInfo> GetOrAllocScratchCached(ComputeState& cs,
    DirectBindCache& dbc, ShapeKey shape_key, hipStream_t stream);

// Zero an already-allocated scratch buffer (no-op if none exists for shape_key).
void ZeroScratchFor(ComputeState& cs, ShapeKey shape_key, hipStream_t stream);

// ── Staging buffer substrate ─────────────────────────────────────────────────
// EP-owned device buffers that give pointer stability for hipGraph capture.
// Allocated once (plain hipMalloc) and reused for the compute state's lifetime
// to avoid the stream-ordered-pool growth that hipMallocAsync incurs.

// Allocate staging buffers (one per program input/output parameter).  Batched
// buffers (batch on axis 0) are sized to max_dynamic_batch so a single set of
// buffers serves every compiled bucket; all others are sized exactly.  When static
// seq-padding is active the buffers are already sized to the padded (target_len)
// shape because that is the compiled program's shape, so no extra sizing is needed
// here.
//
// When buffers already exist they are reused, EXCEPT when they are too small for
// `param_shapes` -- then they are torn down (graphs first; see the body) and rebuilt.
// That check only runs where it can fire, and only once per shape_key: the legacy
// hipGraph path frees staging on every program change, so its buffers always match
// the current program and the scan would be pure per-token overhead.
void AllocateStaging(ComputeState& cs,
    const migraphx::program_parameter_shapes& param_shapes, hipStream_t stream,
    const DynamicBatchContext& dyn, ShapeKey shape_key);

// Copy ORT input tensors into their staging buffers, padding batched inputs up to
// the target bucket batch when dynamic batching is active, and padding named
// inputs up to target_len on their token axis when static seq-padding is active.
// Driven by the flat `bind.input_copies` plan (built once by BindStagingParams),
// so the steady-state copy does no parameter-name/std::string/map-lookup work.
void CopyInputsToStaging(ComputeState& cs,
    const StagingBindResult& bind,
    const Ort::KernelContext& ctx, hipStream_t stream,
    const DynamicBatchContext& dyn,
    const StaticSeqContext& seq);

// Steady-state fusion of the shape scan and the coalesced gather: when the coalesced
// arena is active, its residency is known host-resident, and the bind for shape_key is
// cached, this reads each input's data pointer and copies it into the arena in a single
// pass (so the later CopyInputsToStaging is skipped).  Returns false -- caller keeps its
// normal scan + copy -- when the coalesced path does not apply.  Caller guarantees no
// seq padding is active for this call.
bool TryFusedCoalesceGather(ComputeState& cs,
    const Ort::KernelContext& ctx, const DynamicBatchContext& dyn,
    ShapeKey shape_key, hipStream_t stream);

// StagingBindResult is defined in mgx_ep.h (cached per shape hash on ComputeState).

// Bind staging input/output buffers and the EP-owned scratch buffer as program
// parameters for the given compiled shape.
StagingBindResult BindStagingParams(ComputeState& cs,
    const migraphx::program_parameter_shapes& param_shapes,
    ShapeKey shape_key, hipStream_t stream);

// Copy staging output buffers back into the ORT output tensors, slicing batched
// outputs down to the requested batch when dynamic batching is active, and slicing
// named outputs down to real_len on their token axis when static seq-padding is active.
// The per-output staging source pointer is read from bind.bound_output_data (resolved
// once by BindStagingParams), so no per-call staging_outputs map lookup is needed.
void CopyStagingOutputsToOrt(const StagingBindResult& bind,
    const Ort::KernelContext& ctx, hipStream_t stream,
    const DynamicBatchContext& dyn,
    const StaticSeqContext& seq);

// Free all staging buffers and reset the allocation flag (used when the program
// is recompiled for a new shape so buffers are re-sized on next use).  Buffers are
// allocated with hipMallocAsync, so a stream is required to release them via
// hipFreeAsync (freed in stream order with any following AllocateStaging).
void FreeStaging(ComputeState& cs, hipStream_t stream);

// ── hipGraph capture / replay ────────────────────────────────────────────────

// Destroy all captured graphs held by a compute state (used to invalidate the
// cache when the underlying program is recompiled).
void DestroyHipGraphs(ComputeState& cs);

// Destroy only the graphs captured for one shape key (both binding modes).  Used
// when a single program is evicted from the co-resident cache: its captured
// graphs hold device pointers into that program's own arguments, so they must go
// with it while every other resident program's graph survives.
//
// Unlike DestroyHipGraphs -- which callers pair with a wholesale bind-cache clear --
// this drops one key, so the CALLER must erase that key from direct_bind_cache and
// staging_bind_cache (both hold a raw CapturedHipGraph*).  RetainProgram does.
// Callers must also have drained the stream: destroying an executing graph is UB.
void DestroyHipGraphsFor(ComputeState& cs, ShapeKey shape_key);

// Warm up and capture a staging-path hipGraph for the currently bound `params` (no ORT
// KernelContext required).  Exposed so load-time prewarm (ExecutionProvider::PrewarmHipGraphs)
// can capture every compiled bucket off the hot path; the staging dispatcher
// (RunProgramOrHipGraph) also uses it for lazy first-use capture.  Returns false (and
// disables hipGraph on the state) if capture fails, so callers fall back to eager.
bool WarmupAndCaptureHipGraph(ComputeState& cs, hipStream_t stream,
    migraphx::program& program, migraphx::program_parameters& params,
    const std::vector<std::size_t>& prog_output_indices, ShapeKey shape_key);

// Dispatch a program run: replay a cached hipGraph for shape_key, capture one
// on first use, or fall back to an eager run if capture fails.  `bind.params` must
// already be bound to staging buffers/scratch and inputs already staged.  The
// captured-graph and scratch-slot pointers are cached on `bind` after the first
// call so steady-state replay does no hip_graph_cache / scratch_bufs lookups.
// Extra (non-pre-bound) outputs are materialized into ORT after the launch.
void RunProgramOrHipGraph(ComputeState& cs, hipStream_t stream,
    const Ort::KernelContext& ctx,
    migraphx::program& program,
    StagingBindResult& bind,
    ShapeKey shape_key,
    const DynamicBatchContext& dyn);

// Direct-bind (zero-copy) dispatch: replay a cached hipGraph captured against the
// device pointers in `dbc`, capture one on first use, or fall back to eager on
// pointer drift.  The caller fills `dbc.cur_input_ptrs`/`cur_output_ptrs` with the
// current device pointers (in `dbc.inputs`/`outputs` order); these are compared
// positionally against the captured graph's pointers on every replay.  `dbc.params`
// is (re)bound here only when a capture or eager run is needed -- the steady-state
// replay never touches it.  A drift mismatch re-captures, and repeated drift flips
// `enable_flag` false (per-session disable) using `recapture_count`.  Requires that
// no batch/seq padding is needed for this call (the caller guarantees this).
// Two callers share this, each passing its own enable flag + recapture counter: the
// pure-direct path (ORT input+output pointers, no staging copy) and the coalesced path
// (arena input pointers + ORT output pointers).
void RunProgramOrHipGraphDirect(ComputeState& cs, hipStream_t stream,
    const Ort::KernelContext& ctx,
    migraphx::program& program,
    DirectBindCache& dbc,
    ShapeKey shape_key,
    const std::optional<ScratchBindInfo>& scratch,
    const DynamicBatchContext& dyn,
    bool& enable_flag,
    int& recapture_count);

// Copy every program output whose index is NOT in `prog_output_indices` (i.e. the
// non-pre-bound "extra" outputs, such as a KV cache) to its matching ORT output
// tensor, device-to-device on `stream`.  These are the outputs the hipGraph replay
// path would otherwise materialize; the eager run paths (staging / direct / no-graph)
// share this to avoid three copies of the same gather-and-copy loop.
void CopyUnboundOutputsToOrt(const Ort::KernelContext& ctx, hipStream_t stream,
    migraphx::arguments& outputs, const std::vector<std::size_t>& prog_output_indices,
    const std::vector<std::size_t>& mgx_to_ort);

}  // namespace mgx_ep
