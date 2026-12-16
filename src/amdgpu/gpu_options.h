// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <string_view>
using namespace std::literals::string_view_literals;  // NOLINT(build/namespaces_literals)

namespace gpu_ep {

constexpr auto kDirectMLBackend = "directml";
constexpr auto kMIGraphXBackend = "migraphx";
constexpr auto kHipBackend = "hip";

namespace provider_option {
// Umbrella options, independent of the backends that are built.
constexpr auto kProfile = "profile"sv;
constexpr auto kDeviceId = "device_id"sv;
constexpr auto kCacheDir = "cache_dir"sv;
constexpr auto kModelArch = "model_arch"sv;
constexpr auto kModelFw = "model_fw"sv;  // caller framework hint, e.g. "webnn" (routes to DirectML)

#ifdef USE_MIGRAPHX
// MIGraphX-only options, relayed to the migraphx backend. Without USE_MIGRAPHX they are not
// recognized and the parser silently ignores them (IgnoreUnknownKeys).
constexpr auto kDisableCaching = "disable_caching"sv;
constexpr auto kForceRecompile = "force_recompile"sv;
// Compile missing MXR programs at session creation instead of on the first Run
constexpr auto kPrecompileAtLoad = "precompile_at_load"sv;
constexpr auto kExhaustiveTune = "exhaustive_tune"sv;
// Compile-time vs optimization trade-off, relayed verbatim to the migraphx
// backend, which owns the grammar (eager|balanced|maximum).
constexpr auto kComputeMode = "compute_mode"sv;
constexpr auto kMlssUseSpecificOps = "mlss_use_specific_ops"sv;
constexpr auto kHiprtcDisableProcesses = "hiprtc_disable_processes"sv;
constexpr auto kCpuControlFlow = "cpu_control_flow"sv;
constexpr auto kHipGraphEnable = "hip_graph_enable"sv;
// Static sequence-length padding (forwarded verbatim to the migraphx backend, which
// implements the pad/slice). The umbrella only needs to recognize + relay these.
constexpr auto kStaticPadSeq = "static_pad_seq"sv;
constexpr auto kStaticPadSeqLen = "static_pad_seq_len"sv;
constexpr auto kStaticPadInputs = "static_pad_inputs"sv;
constexpr auto kStaticPadOutputs = "static_pad_outputs"sv;
#endif
}  // provider_option

}  // gpu_ep
