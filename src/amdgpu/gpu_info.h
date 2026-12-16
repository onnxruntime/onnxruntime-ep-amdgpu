// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <string_view>
#include "common/plugin_ep_utils.h"

namespace fs = std::filesystem;

namespace gpu_ep {

enum class Profile {
    Auto,
    Eager,
    Optimized,
    MIGraphX,
    DirectX,
    Hip
};

// Backend EP library a session is delegated to.
enum class Backend {
    DirectML,
    MIGraphX,
    Hip
};

// Default GPU backend: used wherever the wrapper falls back to "the" GPU backend (Auto gfx11/gfx12
// bucket, HIP ASIC-query failure, Auto/Optimized/MIGraphX profiles). Historically MIGraphX; when the
// MIGraphX backend is not built (USE_MIGRAPHX off) it is HIP, then DirectML.
#if defined(USE_MIGRAPHX)
inline constexpr Backend kDefaultGpuBackend = Backend::MIGraphX;
inline constexpr Profile kDefaultGpuProfile = Profile::MIGraphX;
#elif defined(USE_HIP)
inline constexpr Backend kDefaultGpuBackend = Backend::Hip;
inline constexpr Profile kDefaultGpuProfile = Profile::Hip;
#elif defined(USE_DML)
inline constexpr Backend kDefaultGpuBackend = Backend::DirectML;
inline constexpr Profile kDefaultGpuProfile = Profile::DirectX;
#else
#error "The AMDGPU EP needs at least one backend: USE_MIGRAPHX, USE_HIP or USE_DML"
#endif

constexpr std::string_view ToString(Backend backend) noexcept {
    switch (backend) {
        case Backend::DirectML: return "DirectML";
        case Backend::MIGraphX: return "MIGraphX";
        case Backend::Hip:      return "Hip";
    }
    return "unknown";
}

struct ProviderInfo {
    // Umbrella options (routing, device selection), independent of the backends that are built.
    Profile profile{Profile::Auto};
    std::optional<int> device_id{};
    std::optional<fs::path> cache_dir{};
    std::optional<std::string> model_arch{};
    std::optional<std::string> model_fw{};  // caller framework (e.g. "webnn"); "webnn" -> DirectML

#ifdef USE_MIGRAPHX
    // MIGraphX-only options, relayed to the migraphx backend (see create_migraphx_backend).
    std::optional<bool> disable_caching{};
    std::optional<bool> force_recompile{};
    std::optional<bool> precompile_at_load{};
    std::optional<bool> exhaustive_tune{};
    std::optional<bool> hiprtc_disable_processes{};
    // Relayed verbatim to the migraphx backend, which validates it.
    std::optional<std::string> compute_mode{};
    std::optional<std::string> mlss_use_specific_ops{};
    std::optional<bool> cpu_control_flow{};
    std::optional<std::string> hip_graph_enable{};
    // Static seq-padding: recognized here only so the umbrella can relay them to the
    // migraphx backend (which implements the pad/slice). Stored as strings verbatim.
    std::optional<std::string> static_pad_seq{};
    std::optional<std::string> static_pad_seq_len{};
    std::optional<std::string> static_pad_inputs{};
    std::optional<std::string> static_pad_outputs{};
#endif

    ProviderInfo() = default;

    explicit ProviderInfo(const ProviderOptions& provider_options);
};

}  // namespace gpu_ep
