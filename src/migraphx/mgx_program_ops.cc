// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "mgx_program_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include "hip/capture_lock.h"

namespace mgx_ep {

bool program_outputs_are_standard(const migraphx::program& prog) {
    // Dynamic outputs are copied out from their runtime shape, so only static ones must be standard.
    const auto outputs{prog.get_output_shapes()};
    return std::all_of(outputs.begin(), outputs.end(),
        [](const migraphx::shape& shape) { return shape.dynamic() || shape.standard(); });
}

bool program_has_dynamic_outputs(const migraphx::program& prog) {
    const auto outputs{prog.get_output_shapes()};
    return std::any_of(outputs.begin(), outputs.end(),
        [](const migraphx::shape& shape) { return shape.dynamic(); });
}

bool load_compiled_program(migraphx::program& prog, const fs::path& path)
try {
    if (!path.empty() && exists(path)) {
        const auto capture_lock{hip::CaptureSharedLock()};
        auto loaded{migraphx::load(path.string().c_str())};
        if (!program_outputs_are_standard(loaded)) {
            return false;
        }
        prog = std::move(loaded);
        return true;
    }
    return false;
} catch (const std::exception&) {
    return false;
}

// Best-effort, like load_compiled_program: the .mxr is only a cache, so failing to
// write it (unwritable dir, disk full, or bad_alloc -- migraphx::save materialises
// the whole program, weights included, in host memory twice) must not fail a
// session whose program compiled fine. A partial file is removed so it is never
// loaded later.
bool save_compiled_program(const migraphx::program& prog, const fs::path& path, std::string* error) {
    if (path.empty()) {
        return false;
    }
    try {
        migraphx::file_options options;
        options.set_file_format("msgpack");
        // Store large literals in a memory-mapped <mxr>.<id>.data file beside the .mxr instead
        // of inline msgpack blobs, so loading skips copying the weights through the value tree.
        if (const char* env{std::getenv("ORT_MIGRAPHX_EXTERNAL_WEIGHTS")}; env != nullptr && std::string_view{env} == "1") {
            options.set_external_weights_threshold(128 * 1024);
        }
        const auto capture_lock{hip::CaptureSharedLock()};
        migraphx::save(prog, path.string().c_str(), options);
        return true;
    } catch (const std::exception& e) {
        std::error_code ec;
        fs::remove(path, ec);
        if (error != nullptr) {
            *error = e.what();
        }
        return false;
    }
}

void calibrate_and_quantize(const migraphx::program& prog, const migraphx::target& target,
    const migraphx::program_parameters& params,
    bool fp16_enable, bool bf16_enable, bool int8_enable, bool fp8_enable, bool int8_calibration_cache_available,
    const std::unordered_map<std::string, float>& dynamic_range_map)
{
    const auto capture_lock{hip::CaptureSharedLock()};
    if ((int8_enable ^ fp8_enable) && int8_calibration_cache_available) {
        const auto param_shapes{prog.get_parameter_shapes()};
        std::unordered_set<std::string> program_param_names;
        for (const char* name : param_shapes.names()) {
            program_param_names.emplace(name);
        }
        // The calibration table has one range per tensor, including each graph input. migraphx looks
        // calibration data up by *program parameter name* and expects a full tensor there, so a scalar
        // range stored under a parameter's own name (e.g. "input") replaces the real input data and makes
        // quantization throw "Incorrect shape {float_type, {1}, {0}} for parameter: input".
        // Keep the ranges, but under a reserved prefix so they can never collide with a parameter name.
        static constexpr std::string_view kRangeKeyPrefix{"__mgx_ep_dynamic_range__"};
        for (const auto& [key, value] : dynamic_range_map) {
            const std::string range_key{std::string{kRangeKeyPrefix} + key};
            if (program_param_names.count(range_key) != 0) {
                continue;  // a model parameter really uses the reserved prefix; never overwrite it
            }
            const auto shape{migraphx::shape(migraphx_shape_float_type)};
            params.add(range_key.c_str(), migraphx::argument(shape, const_cast<float*>(&value)));
        }
        if (int8_enable) {
            migraphx::quantize_int8_options options;
            options.add_calibration_data(params);
            options.add_op_name("convolution");
            options.add_op_name("dot");
            migraphx::quantize_int8(prog, target, options);
        } else if (fp8_enable) {
            migraphx::quantize_fp8_options options;
            options.add_calibration_data(params);
            migraphx::quantize_fp8(prog, target, options);
        }
    }
    if (fp16_enable) {
        migraphx::quantize_fp16(prog);
    }
    if (bf16_enable) {
        migraphx::quantize_bf16(prog);
    }
}

// Render already-escaped cache paths as the {"read_only_problem_cache_files":[...]} object
// that migraphx's relaxed-JSON backend-option parser expects.
static std::string build_read_only_problem_cache_option(const std::vector<std::string>& problem_cache_paths) {
    std::string json{R"({"read_only_problem_cache_files":[)"};
    for (std::size_t i{0}; i < problem_cache_paths.size(); ++i) {
        if (i != 0) {
            json += ',';
        }
        json += '"' + problem_cache_paths[i] + '"';
    }
    json += "]}";
    return json;
}

void compile_program(const migraphx::program& prog, const migraphx::target& target, bool exhaustive_tune,
    const std::string& mlss_use_specific_ops, ComputeMode compute_mode,
    const std::vector<std::string>& problem_cache_paths, bool hiprtc_disable_processes) {
    migraphx::compile_options options;
    options.set_fast_math(false);

    // The EP calls this a compute mode; migraphx calls the same concept a compile
    // mode. ComputeMode's enumerator values are migraphx's compile_modes values
    // (see mgx_info.h), so this cast is a straight pass-through. migraphx snaps
    // an unknown value to the nearest mode rather than reporting an error, so
    // assert the correspondence at compile time instead.
    static_assert(static_cast<std::int8_t>(ComputeMode::Eager) == migraphx_compile_mode_eager);
    static_assert(static_cast<std::int8_t>(ComputeMode::Balanced) == migraphx_compile_mode_balanced);
    static_assert(static_cast<std::int8_t>(ComputeMode::Maximum) == migraphx_compile_mode_max);
    options.set_compile_mode(static_cast<std::int8_t>(compute_mode));

    // migraphx's own max mode sets the exhaustive-tune flag on the context
    // (target.cpp), but constructs compile_ops from the unmutated
    // options.exhaustive_tune, so on this build max would be close to a no-op.
    // Set the flag here so Maximum means something without patching migraphx.
    options.set_exhaustive_tune_flag(exhaustive_tune || compute_mode == ComputeMode::Maximum);

    options.set_advance_backend_option("standardize_outputs", true);

    // read_only_problem_cache_files are system-level/shipped caches migraphx must never write
    // back. Passed as a %s argument so a '%' in a path is not read as a format specifier.
    // migraphx builds with the problem-cache feature consume the key; older ones ignore it.
    if (!problem_cache_paths.empty()) {
        const auto json{build_read_only_problem_cache_option(problem_cache_paths)};
        options.set_advance_backend_options("%s", json.c_str());
    }
    // Compile hiprtc kernels in-process (sequentially) instead of spawning
    // migraphx-hiprtc-driver. Only sent when requested; the compiled program is unaffected.
    if (hiprtc_disable_processes) {
        options.set_advance_backend_option("hiprtc_disable_processes", true);
    }
#ifdef _WIN32
    // Default MLIR op selection. MIGraphX gives this backend option the lowest precedence,
    // so MIGRAPHX_MLIR_USE_SPECIFIC_OPS, when set, still overrides it.
    options.set_advance_backend_option("mlir_use_specific_ops",
        std::vector<std::string>{"dot", "convolution", "fused", "attention"});
#endif
    if (!mlss_use_specific_ops.empty()) {
        // MIGraphX expects a list of op names; split the comma-separated value.
        std::vector<std::string> ops;
        std::string_view rest{mlss_use_specific_ops};
        while (!rest.empty()) {
            const auto pos{rest.find(',')};
            if (const auto op{rest.substr(0, pos)}; !op.empty()) {
                ops.emplace_back(op);
            }
            if (pos == std::string_view::npos) {
                break;
            }
            rest.remove_prefix(pos + 1);
        }
        options.set_advance_backend_option("mlss_use_specific_ops", ops);
        if (ranges::any_of(ops, [](const std::string& op) { return op == "conv"; })) {
            options.set_advance_backend_option("convolution_layout", "channels_first");
        }
    }
    {
        const auto capture_lock{hip::CaptureSharedLock()};
        prog.compile(target, options);
    }
    if (!program_outputs_are_standard(prog)) {
        throw std::runtime_error{
            "MIGraphX compiled a non-standard output for ONNX Runtime"};
    }
}

}  // namespace mgx_ep
