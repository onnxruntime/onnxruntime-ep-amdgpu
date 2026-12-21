// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "mgx_precompile.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <string>
#include <string_view>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

#include "mgx_program_ops.h"
#include "mgx_utils.h"

namespace mgx_ep {

namespace {

Map<std::vector<std::int64_t>> collect_graph_input_shapes(const Ort::ConstGraph& graph,
    const Ort::ConstNode& fused_node)
{
    Map<std::vector<std::int64_t>> graph_shapes;
    const auto add_shape = [&](const Ort::ConstValueInfo& input) {
        if (input == nullptr || input.IsConstantInitializer()) {
            return;
        }
        graph_shapes[input.GetName()] = input.TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
    };
    for (const auto& input : GetValueInfos(fused_node.GetInputs())) {
        add_shape(input);
    }
    for (const auto& input : GetValueInfos(graph.GetInputs())) {
        add_shape(input);
    }
    for (const auto& input : GetValueInfos(fused_node.GetImplicitInputs())) {
        add_shape(input);
    }
    return graph_shapes;
}

bool non_batch_dims_are_concrete(const std::vector<std::int64_t>& shape)
{
    if (shape.empty()) {
        return false;
    }
    for (std::size_t j{1}; j < shape.size(); ++j) {
        if (shape[j] == -1) {
            return false;
        }
    }
    return true;
}

bool all_dims_are_concrete(const std::vector<std::int64_t>& shape)
{
    if (shape.empty()) {
        return false;
    }
    for (const auto dim : shape) {
        if (dim == -1) {
            return false;
        }
    }
    return true;
}

std::vector<std::int64_t> base_shape_from_graph_shape(const std::vector<std::int64_t>& shape)
{
    if (shape.size() > 1) {
        return {shape.begin() + 1, shape.end()};
    }
    return {};
}

std::vector<std::int64_t> effective_shape_for_bucket_batch(const std::vector<std::int64_t>& base,
    std::size_t bucket_batch)
{
    std::vector<std::int64_t> shape;
    shape.push_back(static_cast<std::int64_t>(bucket_batch));
    shape.insert(shape.end(), base.begin(), base.end());
    return shape;
}

PrecompilePlan ineligible_plan()
{
    return {false, false, {}, {}};
}

// key feeds cached_programs; hex names the .mxr file on disk.
struct PlanTarget {
    hash::ShapeKey key;
    std::string hex;
    std::size_t batch_size;
};

PlanTarget make_plan_target(const hash::Value& v, std::size_t batch_size)
{
    return {hash::ShapeKeyOf(v), hash::ToHex(v), batch_size};
}

std::vector<PlanTarget> build_plan_targets(bool bucketed,
    const std::vector<std::size_t>& batch_sizes, const Map<std::vector<std::int64_t>>& shapes_by_name,
    const Map<std::size_t>& input_name_indices)
{
    if (bucketed) {
        std::vector<PlanTarget> targets;
        targets.reserve(batch_sizes.size());
        for (const auto batch_size : batch_sizes) {
            targets.push_back(make_plan_target(
                ShapeHashForBucketBatch(input_name_indices, shapes_by_name, batch_size), batch_size));
        }
        return targets;
    }
    return {make_plan_target(ShapeHashForStaticShapes(input_name_indices, shapes_by_name), 0)};
}


// ---- Prototype: one symbolic-batch program instead of one program per bucket ----------------
// ORT_MIGRAPHX_SYMBOLIC_BATCH=1: compile the model once with a symbolic batch dimension whose
// optimals are the bucket sizes (migraphx split_sym_dim builds one submodule per bucket, sharing
// the weights), save it as a single .mxr, and register that one program under every bucket key.
// Run-time bucketing/padding is unchanged: a request padded to bucket b runs submodule b.
bool symbolic_batch_enabled()
{
    const char* env{std::getenv("ORT_MIGRAPHX_SYMBOLIC_BATCH")};
    return env != nullptr && std::string_view{env} == "1";
}

fs::path symbolic_mxr_path(const fs::path& cache_dir, const std::string& mxr_prefix,
    const std::vector<PlanTarget>& targets)
{
    std::string ids;
    for (const auto& t : targets) {
        ids += t.hex;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016zx", std::hash<std::string>{}(ids));
    return cache_dir / (mxr_prefix + "sym-" + buf + ".mxr");
}

void register_for_all(CachedPrograms& cached_programs, const std::vector<PlanTarget>& targets,
    const migraphx::program& program)
{
    for (const auto& t : targets) {
        cached_programs.insert_or_assign(t.key, program);  // shared handle, no copy of the program
    }
}

migraphx::dynamic_dimension make_batch_symbol(const std::vector<std::size_t>& batch_sizes)
{
    std::vector<std::size_t> opts{batch_sizes};
    std::sort(opts.begin(), opts.end());
    migraphx_optimals_t opt_handle{};
    migraphx::call(&migraphx_optimals_create, &opt_handle, opts.data(), opts.size());
    const migraphx::optimals optimals{opt_handle, migraphx::own{}};
    const migraphx::dynamic_dimension range{1, opts.back(), optimals};
    return migraphx::dynamic_dimension{"ort_batch", {{"ort_batch", range}}};
}

migraphx::dynamic_dimensions make_dyn_dims(const migraphx::dynamic_dimension& batch,
    const std::vector<std::int64_t>& base)
{
    std::vector<migraphx::dynamic_dimension> dims{batch};
    for (const auto d : base) {
        dims.emplace_back(std::to_string(d));  // symbolic constant: a shape mixes no range dims
    }
    std::vector<const_migraphx_dynamic_dimension_t> ptrs;
    for (const auto& d : dims) {
        ptrs.push_back(d.get_handle_ptr());
    }
    migraphx_dynamic_dimensions_t handle{};
    migraphx::call(&migraphx_dynamic_dimensions_create, &handle, ptrs.data(), ptrs.size());
    return migraphx::dynamic_dimensions{handle, migraphx::own{}};
}
}  // namespace

PrecompilePlan BuildPrecompilePlan(const Ort::ConstGraph& graph, const Ort::ConstNode& fused_node,
    const Map<std::size_t>& input_name_indices, std::size_t max_dynamic_batch,
    std::string_view compile_batches)
{
    if (input_name_indices.empty()) {
        return ineligible_plan();
    }

    const auto graph_shapes{collect_graph_input_shapes(graph, fused_node)};
    auto batch_sizes{GenerateCompiledBatchSizes(max_dynamic_batch, compile_batches)};

    if (!batch_sizes.empty()) {
        Map<std::vector<std::int64_t>> shapes_by_name;
        for (const auto& [name, _] : input_name_indices) {
            const auto shape_it{graph_shapes.find(name)};
            if (shape_it == graph_shapes.end()) {
                return ineligible_plan();
            }
            const auto& shape{shape_it->second};
            if (!non_batch_dims_are_concrete(shape)) {
                return ineligible_plan();
            }
            shapes_by_name.emplace(name, base_shape_from_graph_shape(shape));
        }
        return {true, true, std::move(batch_sizes), std::move(shapes_by_name)};
    }

    Map<std::vector<std::int64_t>> shapes_by_name;
    for (const auto& [name, _] : input_name_indices) {
        const auto shape_it{graph_shapes.find(name)};
        if (shape_it == graph_shapes.end()) {
            return ineligible_plan();
        }
        const auto& shape{shape_it->second};
        if (!all_dims_are_concrete(shape)) {
            return ineligible_plan();
        }
        shapes_by_name.emplace(name, shape);
    }

    batch_sizes.push_back(1);
    return {true, false, std::move(batch_sizes), std::move(shapes_by_name)};
}

hash::Value ShapeHashForBucketBatch(const Map<std::size_t>& input_name_indices,
    const Map<std::vector<std::int64_t>>& base_shapes_by_name, std::size_t bucket_batch)
{
    hash::Value input_shapes_hash{};
    for (const auto& [name, _] : input_name_indices) {
        const auto shape{effective_shape_for_bucket_batch(base_shapes_by_name.at(name), bucket_batch)};
        hash::Hash(input_shapes_hash, shape);
    }
    return input_shapes_hash;
}

hash::Value ShapeHashForStaticShapes(const Map<std::size_t>& input_name_indices,
    const Map<std::vector<std::int64_t>>& shapes_by_name)
{
    hash::Value input_shapes_hash{};
    for (const auto& [name, _] : input_name_indices) {
        hash::Hash(input_shapes_hash, shapes_by_name.at(name));
    }
    return input_shapes_hash;
}

bool AnyPlannedTargetMissing(const PrecompilePlan& plan, const Map<std::size_t>& input_name_indices,
    const CachedPrograms& cached_programs)
{
    const auto& [eligible, bucketed, batch_sizes, shapes_by_name]{plan};
    if (!eligible) {
        return true;
    }
    for (const auto& target : build_plan_targets(bucketed, batch_sizes, shapes_by_name, input_name_indices)) {
        if (cached_programs.count(target.key) == 0) {
            return true;
        }
    }
    return false;
}

Ort::Status PreloadMxrPrograms(const PrecompilePlan& plan, const Map<std::size_t>& input_name_indices,
    CachedPrograms& cached_programs, bool force_recompile, const fs::path& cache_dir,
    const std::string& mxr_prefix)
{
    const auto& [eligible, bucketed, batch_sizes, shapes_by_name]{plan};
    if (!eligible || cache_dir.empty()) {
        return STATUS_OK;
    }

    if (force_recompile) {
        return STATUS_OK;
    }

    if (bucketed && symbolic_batch_enabled()) {
        const auto targets{build_plan_targets(bucketed, batch_sizes, shapes_by_name, input_name_indices)};
        migraphx::program program;
        if (load_compiled_program(program, symbolic_mxr_path(cache_dir, mxr_prefix, targets))) {
            register_for_all(cached_programs, targets, program);
        }
        return STATUS_OK;
    }

    // Deserialising a .mxr is CPU-bound host work (msgpack -> value tree -> program) and the
    // buckets are independent, so load them on a few threads instead of one after another.
    std::vector<std::pair<hash::ShapeKey, fs::path>> todo;
    for (const auto& target : build_plan_targets(bucketed, batch_sizes, shapes_by_name, input_name_indices)) {
        if (cached_programs.count(target.key) == 0) {
            todo.emplace_back(target.key, cache_dir / (mxr_prefix + target.hex + ".mxr"));
        }
    }
    if (todo.empty()) {
        return STATUS_OK;
    }

    std::size_t threads{std::max(1u, std::thread::hardware_concurrency())};
    if (const char* env{std::getenv("ORT_MIGRAPHX_PRELOAD_THREADS")}; env != nullptr && *env != '\0') {
        threads = std::max<std::size_t>(1, std::strtoul(env, nullptr, 10));
    }
    threads = std::min(threads, todo.size());

    std::vector<migraphx::program> programs(todo.size());
    std::vector<char> loaded(todo.size(), 0);
    auto load_one{[&](std::size_t i) { loaded[i] = load_compiled_program(programs[i], todo[i].second) ? 1 : 0; }};
    if (threads == 1) {
        for (std::size_t i = 0; i < todo.size(); ++i) {
            load_one(i);
        }
    } else {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (std::size_t w = 0; w < threads; ++w) {
            pool.emplace_back([&] {
                for (std::size_t i = next++; i < todo.size(); i = next++) {
                    load_one(i);
                }
            });
        }
        for (auto& t : pool) {
            t.join();
        }
    }
    for (std::size_t i = 0; i < todo.size(); ++i) {
        if (loaded[i] != 0) {
            cached_programs.emplace(todo[i].first, std::move(programs[i]));
        }
    }

    return STATUS_OK;
}

Ort::Status CompileMissingPrograms(const PrecompilePlan& plan, const Map<std::size_t>& input_name_indices,
    std::string_view onnx_string, const InMemoryInitializers& in_memory_initializers,
    CachedPrograms& cached_programs, const migraphx::target& target,
    bool fp16_enable, bool bf16_enable, bool int8_enable, bool fp8_enable,
    bool int8_calibration_cache_available, const Map<float>& dynamic_ranges, bool exhaustive_tune,
    const std::string& mlss_use_specific_ops, ComputeMode compute_mode,
    const std::vector<std::string>& problem_cache_paths, bool hiprtc_disable_processes,
    bool disable_compiled_model_caching,
    const fs::path& model_path, const fs::path& external_data_dir, const fs::path& cache_dir,
    const std::string& mxr_prefix)
{
    const auto& [eligible, bucketed, batch_sizes, shapes_by_name]{plan};
    if (!eligible) {
        return STATUS_OK;
    }

    const auto external_data_dir_resolved{external_data_dir.empty() ?
        model_path.parent_path() : external_data_dir};

    if (bucketed && symbolic_batch_enabled()) {
        const auto targets{build_plan_targets(bucketed, batch_sizes, shapes_by_name, input_name_indices)};
        if (std::all_of(targets.begin(), targets.end(),
                [&](const auto& t) { return cached_programs.count(t.key) != 0; })) {
            return STATUS_OK;
        }
        migraphx::onnx_options onnx_options;
        onnx_options.set_external_data_path(external_data_dir_resolved.string());
        in_memory_initializers.Register(onnx_options);
        const auto batch{make_batch_symbol(batch_sizes)};
        for (const auto& [name, _] : input_name_indices) {
            onnx_options.set_dyn_input_parameter_shape(name, make_dyn_dims(batch, shapes_by_name.at(name)));
        }
        auto program{migraphx::parse_onnx_buffer(std::string{onnx_string}, onnx_options)};
        migraphx::program_parameters params;
        calibrate_and_quantize(program, target, params, fp16_enable, bf16_enable, int8_enable, fp8_enable,
            int8_calibration_cache_available, dynamic_ranges);
        compile_program(program, target, exhaustive_tune, mlss_use_specific_ops, compute_mode,
            problem_cache_paths, hiprtc_disable_processes);
        if (!disable_compiled_model_caching && !cache_dir.empty()) {
            save_compiled_program(program, symbolic_mxr_path(cache_dir, mxr_prefix, targets));
        }
        register_for_all(cached_programs, targets, program);
        return STATUS_OK;
    }

    for (const auto& plan_target : build_plan_targets(bucketed, batch_sizes, shapes_by_name, input_name_indices)) {
        if (cached_programs.count(plan_target.key) != 0) {
            continue;
        }

        fs::path mxr_path;
        if (!cache_dir.empty()) {
            mxr_path = cache_dir / (mxr_prefix + plan_target.hex + ".mxr");
        }

        migraphx::onnx_options onnx_options;
        onnx_options.set_external_data_path(external_data_dir_resolved.string());
        in_memory_initializers.Register(onnx_options);
        for (const auto& [name, _] : input_name_indices) {
            const auto shape{bucketed ?
                effective_shape_for_bucket_batch(shapes_by_name.at(name), plan_target.batch_size) :
                shapes_by_name.at(name)};
            onnx_options.set_input_parameter_shape(name, {shape.begin(), shape.end()});
        }
        auto program{migraphx::parse_onnx_buffer(std::string{onnx_string}, onnx_options)};
        migraphx::program_parameters params;
        calibrate_and_quantize(program, target, params, fp16_enable, bf16_enable, int8_enable, fp8_enable,
            int8_calibration_cache_available, dynamic_ranges);
        compile_program(program, target, exhaustive_tune, mlss_use_specific_ops, compute_mode,
            problem_cache_paths, hiprtc_disable_processes);
        if (!disable_compiled_model_caching) {
            save_compiled_program(program, mxr_path);
        }
        cached_programs.emplace(plan_target.key, std::move(program));
    }

    return STATUS_OK;
}

std::vector<std::pair<hash::ShapeKey, std::size_t>> SymbolicBucketTargets(const PrecompilePlan& plan,
    const Map<std::size_t>& input_name_indices)
{
    const auto& [eligible, bucketed, batch_sizes, shapes_by_name]{plan};
    std::vector<std::pair<hash::ShapeKey, std::size_t>> result;
    if (!eligible || !bucketed || !symbolic_batch_enabled()) {
        return result;
    }
    for (const auto& t : build_plan_targets(bucketed, batch_sizes, shapes_by_name, input_name_indices)) {
        result.emplace_back(t.key, t.batch_size);
    }
    return result;
}

migraphx::program SelectDefaultProgram(const CachedPrograms& cached_programs, bool bucketed,
    const std::vector<std::size_t>& batch_sizes, const Map<std::vector<std::int64_t>>& shapes_by_name,
    const Map<std::size_t>& input_name_indices)
{
    if (cached_programs.empty()) {
        return {};
    }

    const auto value{bucketed ?
        ShapeHashForBucketBatch(input_name_indices, shapes_by_name, batch_sizes.back()) :
        ShapeHashForStaticShapes(input_name_indices, shapes_by_name)};
    if (const auto it{cached_programs.find(hash::ShapeKeyOf(value))}; it != cached_programs.end()) {
        return it->second;
    }

    return cached_programs.begin()->second;
}

}  // namespace mgx_ep
