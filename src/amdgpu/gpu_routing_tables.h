// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Routing DATA for the AMD GPU umbrella EP, Auto profile — the two tables maintainers edit:
//   kLlmModelArch     : documented P0 LLM families (not a HIP routing gate; OGA names are open-ended)
//   kArchModelBackend : per-(gfx prefix, model_arch) backend overrides (grows large over time)
// Kept in its own header so the growable tables live in one small, self-contained file. The pure
// decision logic that consumes them is in gpu_routing_policy.h; the EP-side glue is in gpu_ep.cc.
//
// TO ADD AN LLM FAMILY:    add one `fnv1a("normalized_name")` entry to kLlmModelArch (and bump size).
// TO PIN AN (arch, model): add `{"gfxNNNN", fnv1a("normalized_name"), Profile::X}` to kArchModelBackend.

#include <array>
#include <cstdint>
#include <string_view>

#include "gpu_info.h"  // Profile

namespace gpu_ep {

// FNV-1a (64-bit). model_arch names are stored as hash constants so the plaintext names appear in
// neither the source nor the shipped binary. Defined here because the tables below hash at compile time.
constexpr std::uint64_t fnv1a(std::string_view s) {
    std::uint64_t h{0xcbf29ce484222325ULL};
    for (const char c : s) {
        h ^= static_cast<std::uint8_t>(c);
        h *= 0x100000001b3ULL;
    }
    return h;
}

// A hash of 0 means "no model_arch supplied" (see model_arch_hash / select_backend). Because model names
// are only stored/compared as hashes, a family that hashed to 0 would be silently unmatchable; the
// static_asserts below guard against it. (A distinct-name hash collision is negligible at 64-bit but
// would be hard to debug, since the plaintext names are not in the binary.)
constexpr std::uint64_t kNoModelArch = 0;

// ============================================================================================
//  ROUTING TABLES — the two things maintainers edit. Machinery (logic) lives in gpu_routing_policy.h.
// ============================================================================================

// (1) Known LLM model_arch families (hashed). Currently the Windows ML P0 LLM set that is tested and
//     supported. "llm" is a generic forward-compat marker. This list does not gate HIP: on gfx115x
//     and gfx117x, Auto routes to HIP whenever model_arch is present (any non-empty value OGA
//     sends). kLlmModelArch is the documented P0 set only.
//     Per-(arch, model) pinning goes in kArchModelBackend below, which IS live.
//     TO ADD AN LLM FAMILY: add one `fnv1a("normalized_name")` entry (and bump the array size).
constexpr std::array<std::uint64_t, 6> kLlmModelArch{{
    fnv1a("llama"), fnv1a("qwen2"), fnv1a("phi3"), fnv1a("mistral"),
    fnv1a("llm"), fnv1a("muse_glimmer"),
}};

// (2) Per-(arch, model) backend override. Highest priority in Auto mode: a matching row wins over the
//     arch defaults (including the gfx115x / gfx117x HIP presence rule). This is the hook for
//     specific GPU + model combinations (e.g. a named arch that must stay on MIGraphX). Empty
//     today; expected to grow.
//     TO ADD AN OVERRIDE: add a row `{"gfxNNNN", fnv1a("normalized_name"), Profile::X}` (and bump size).
struct arch_model_backend {
    std::string_view arch_prefix;   // gfx-name prefix, e.g. "gfx1201"
    std::uint64_t model_arch_hash;  // fnv1a of normalized model_arch
    Profile backend;
};
//     Rows pinning MIGraphX exist only when the MIGraphX backend is built (USE_MIGRAPHX); rows for
//     other backends must be listed in both branches.
#ifdef USE_MIGRAPHX
constexpr std::array<arch_model_backend, 1> kArchModelBackend{{
    // Muse Glimmer (Llama-4-family) runs on the MIGraphX INT4 path on gfx1151 (Strix Halo).
    // Its OGA genai_config model.type is the distinct "muse_glimmer", so pin it to MIGraphX
    // instead of the default gfx1151 HIP route -- WITHOUT catching generic "llama" models.
    // Overrides win over the gfx1151 HIP presence rule (this table is checked first in
    // select_backend()).
    {"gfx1151", fnv1a("muse_glimmer"), Profile::MIGraphX},
}};
#else
// MIGraphX not built: no MIGraphX pins (muse_glimmer on gfx1151 takes the default HIP route).
constexpr std::array<arch_model_backend, 0> kArchModelBackend{};
#endif

static_assert([] {
    for (const auto h : kLlmModelArch) if (h == kNoModelArch) return false;
    return true;
}(), "an LLM family hashed to the no-model sentinel (0); rename or change the sentinel");
static_assert([] {
    for (const auto& r : kArchModelBackend) if (r.model_arch_hash == kNoModelArch) return false;
    return true;
}(), "an override row uses the no-model sentinel (0); it could never match");
#ifndef USE_MIGRAPHX
static_assert([] {
    for (const auto& r : kArchModelBackend) if (r.backend == Profile::MIGraphX) return false;
    return true;
}(), "an override row pins MIGraphX, but the MIGraphX backend is not built");
#endif

}  // namespace gpu_ep
