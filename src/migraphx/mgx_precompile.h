// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <migraphx/migraphx.hpp>

#include "common/murmurhash3.h"
#include "common/plugin_ep_utils.h"
#include "mgx_dynamic_batch.h"
#include "mgx_in_memory_initializers.h"
#include "mgx_info.h"

namespace fs = std::filesystem;

namespace mgx_ep {

// (eligible, bucketed, batch_sizes, shapes_by_name)
// Bucketed: shapes_by_name holds non-batch dims per input; static: full shapes.
using PrecompilePlan = std::tuple<bool, bool, std::vector<std::size_t>, Map<std::vector<std::int64_t>>>;

// Decide what MXR targets exist for this model at Compile() time.
PrecompilePlan BuildPrecompilePlan(const Ort::ConstGraph& graph, const Ort::ConstNode& fused_node,
    const Map<std::size_t>& input_name_indices, std::size_t max_dynamic_batch,
    std::string_view compile_batches);

// The shape hash Compute() uses for a bucket batch size / fixed static shapes.  The
// caller derives the integer key (hash::ShapeKeyOf) and the MXR filename (ToHex).
hash::Value ShapeHashForBucketBatch(const Map<std::size_t>& input_name_indices,
    const Map<std::vector<std::int64_t>>& base_shapes_by_name, std::size_t bucket_batch);

hash::Value ShapeHashForStaticShapes(const Map<std::size_t>& input_name_indices,
    const Map<std::vector<std::int64_t>>& shapes_by_name);

// cached_programs is keyed by ShapeKey (the low 64 bits of the shape hash).
using CachedPrograms = std::unordered_map<hash::ShapeKey, migraphx::program>;

// True when any planned target hash is absent from cached_programs.
bool AnyPlannedTargetMissing(const PrecompilePlan& plan, const Map<std::size_t>& input_name_indices,
    const CachedPrograms& cached_programs);

// Load every planned MXR from disk into cached_programs (no compile).
Ort::Status PreloadMxrPrograms(const PrecompilePlan& plan, const Map<std::size_t>& input_name_indices,
    CachedPrograms& cached_programs, bool force_recompile, const fs::path& cache_dir,
    const std::string& mxr_prefix);

// Compile and save any planned targets still missing from cached_programs.
Ort::Status CompileMissingPrograms(const PrecompilePlan& plan, const Map<std::size_t>& input_name_indices,
    std::string_view onnx_string, const InMemoryInitializers& in_memory_initializers,
    CachedPrograms& cached_programs, const migraphx::target& target,
    bool fp16_enable, bool bf16_enable, bool int8_enable, bool fp8_enable,
    bool int8_calibration_cache_available, const Map<float>& dynamic_ranges, bool exhaustive_tune,
    const std::string& mlss_use_specific_ops, ComputeMode compute_mode,
    const std::vector<std::string>& problem_cache_paths, bool hiprtc_disable_processes,
    bool disable_compiled_model_caching,
    const fs::path& model_path, const fs::path& external_data_dir, const fs::path& cache_dir,
    const std::string& mxr_prefix);

// With ORT_MIGRAPHX_SYMBOLIC_BATCH=1 and a bucketed plan, the (key, batch size) of every
// bucket the one symbolic program is registered under; empty otherwise.
std::vector<std::pair<hash::ShapeKey, std::size_t>> SymbolicBucketTargets(const PrecompilePlan& plan,
    const Map<std::size_t>& input_name_indices);

// Pick the default program to install on ComputeState after load/compile.
migraphx::program SelectDefaultProgram(const CachedPrograms& cached_programs, bool bucketed,
    const std::vector<std::size_t>& batch_sizes, const Map<std::vector<std::int64_t>>& shapes_by_name,
    const Map<std::size_t>& input_name_indices);

}  // namespace mgx_ep
