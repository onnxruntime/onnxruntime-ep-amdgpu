// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Backend-selection policy for the AMD GPU umbrella EP, Auto profile.
// This header holds the pure decision logic (normalization, hashing helpers, and select_backend()). It
// has no I/O and no ORT/HIP dependency beyond the Profile enum, so the policy can be read, extended, and
// unit-tested in isolation. The routing DATA (LLM family set + (arch, model_arch) override table) lives
// in gpu_routing_tables.h; the EP-side glue (ASIC query via HIP, provider options, trace) is in gpu_ep.cc.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "gpu_info.h"            // Profile (used in select_backend's signature)
#include "gpu_routing_tables.h"  // fnv1a, kNoModelArch, kLlmModelArch, kArchModelBackend, arch_model_backend

namespace gpu_ep {

// Normalize a model_arch string (lowercase + trim) before hashing, so "Llama", " llama" all match.
// The routing tables in gpu_routing_tables.h hash the same normalized literals via fnv1a(), so
// runtime and compile-time hashing stay consistent by construction.
inline std::string normalize_model_arch(std::string_view value) {
    std::string s{value};
    std::transform(s.begin(), s.end(), s.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

// Prefix test on a gcnArchName. Matches the rocMLIR/MIGraphX idiom (AmdArchDb.cpp, device_name.cpp),
// which classify archs by gfx-name prefix rather than a parsed integer. Prefix matching also handles
// gcnArchName feature suffixes natively (e.g. "gfx1201:xnack-" starts_with "gfx12").
constexpr bool starts_with(std::string_view s, std::string_view prefix) {
    return s.substr(0, prefix.size()) == prefix;
}

// fnv1a of the normalized model_arch, or kNoModelArch when the caller supplied none (or whitespace
// only). Empty-after-normalize is treated as absent so an empty provider option cannot trip HIP.
inline std::uint64_t model_arch_hash(const std::optional<std::string>& model_arch) {
    if (!model_arch.has_value()) return kNoModelArch;
    const std::string normalized = normalize_model_arch(model_arch.value());
    return normalized.empty() ? kNoModelArch : fnv1a(normalized);
}

// True if the caller framework hint (model_fw provider option) names WebNN. Case-insensitive.
inline bool is_webnn(const std::optional<std::string>& model_fw) {
    return model_fw.has_value() && normalize_model_arch(model_fw.value()) == "webnn";
}

// Pure backend-selection policy. No I/O — unit-testable. Takes the raw gcnArchName ("gfx1201",
// "gfx1100:xnack-"). Only the Auto profile is heuristic-driven; every other profile (explicit backend,
// or Optimized) is honored/dispatched as-is. In Auto mode, in priority order:
//   1. WebNN caller                   -> DirectML (browser/WebNN compatibility carve-out, all ASICs)
//   2. kArchModelBackend (arch prefix + model_arch) override, if any row matches
//   3. HIP-enabled gfx115x / gfx117x + present model_arch -> Hip
//      (gfx115* and gfx117*. OGA gen/LLM hint; any non-empty value. Not a kLlmModelArch scan.)
//   4. gfx11 / gfx12 + present model_arch (OGA) -> DirectML
//      (gfx115x/gfx117x already took step 3 when HIP is built, so on gfx11 this is the non-APU parts)
//   5. gfx11 and newer                -> MIGraphX (kDefaultGpuProfile: Hip when MIGraphX is not built)
//   6. everything below gfx11 (gfx9/gfx10) -> DirectML
// Override rows that pin MIGraphX are compiled out of kArchModelBackend when it is not built.
inline Profile select_backend(std::string_view gfx, std::uint64_t arch_model_hash, bool is_webnn,
                              Profile profile) {

    // 1. WebNN compatibility carve-out: always DirectML, regardless of ASIC (browser path).
    if (is_webnn) return Profile::DirectX;
    // 2. Exact (arch prefix, model_arch) override.
    for (const auto& row : kArchModelBackend) {
        if (arch_model_hash != kNoModelArch && row.model_arch_hash == arch_model_hash &&
            starts_with(gfx, row.arch_prefix)) {
            return row.backend;
        }
    }
#ifdef USE_HIP
    // 3. gfx115x and gfx117x: a present model_arch is an OGA gen/LLM session hint → HIP.
    //    Do not use prefix gfx11.
    if ((starts_with(gfx, "gfx115") || starts_with(gfx, "gfx117")) &&
        arch_model_hash != kNoModelArch) {
        return Profile::Hip;
    }
#endif
    // 4. OGA (present model_arch) on gfx12 and on the remaining gfx11 (non-APU: gfx115x/gfx117x
    //    took step 3 when HIP is built) -> DirectX.
    if (starts_with(gfx, "gfx12") && arch_model_hash != kNoModelArch) return Profile::DirectX;
    if (starts_with(gfx, "gfx11") && arch_model_hash != kNoModelArch) return Profile::DirectX;
    // 5-6. Prefix buckets. gfx117 without model_arch still matches gfx11 → default GPU backend
    //      (MIGraphX, or Hip when MIGraphX is not built).
    if (starts_with(gfx, "gfx11")) return kDefaultGpuProfile;  // RDNA3 / RDNA3.5
    if (starts_with(gfx, "gfx12")) return kDefaultGpuProfile;  // RDNA4
    return Profile::DirectX;                                   // pre-gfx11 (gfx9/gfx10)
}

}  // namespace gpu_ep
