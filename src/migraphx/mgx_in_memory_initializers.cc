// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "mgx_in_memory_initializers.h"

#include <algorithm>
#include <numeric>
#include <type_traits>
#include <utility>

namespace mgx_ep {

namespace {
// Only informational (e.g. in dumped subgraphs): MIGraphX resolves the data by tensor name.
constexpr const char* kInMemoryLocation{"*/_MIGRAPHX_EP_IN_MEMORY_/*"};
// Half of protobuf's 2 GB limit, leaving the rest for the graph itself.
constexpr std::size_t kMaxInlineBytes{std::size_t{1} << 30};

// onnx_options::set_external_initializer arrived after MIGraphX 2.19.  Detect it from the
// headers so the EP still builds against releases without it; there the initializers stay
// in the proto, as they did before this class existed.
template <typename Options, typename = void>
struct HasSetExternalInitializer : std::false_type {};

template <typename Options>
struct HasSetExternalInitializer<Options,
    std::void_t<decltype(std::declval<Options&>().set_external_initializer(
        std::declval<const std::string&>(), std::declval<const char*>(), std::size_t{}))>>
    : std::true_type {};

constexpr bool kCanPassByPointer{HasSetExternalInitializer<migraphx::onnx_options>::value};

// A template, so the call is only compiled when the API exists.
template <typename Options>
void SetExternalInitializer(Options& options, const std::string& name, gsl::span<const std::byte> data)
{
    if constexpr (HasSetExternalInitializer<Options>::value) {
        options.set_external_initializer(name, reinterpret_cast<const char*>(data.data()), data.size());
    }
}
}  // namespace

HandleInitializerDataFunc InMemoryInitializers::Collector()
{
    return [this](const Ort::ConstValueInfo& value_info, gsl::span<const std::byte> data,
                  bool& is_external, std::string& location, int64_t& offset) -> Ort::Status {
        is_external = kCanPassByPointer && !data.empty();
        if (is_external) {
            entries_.push_back({value_info.GetName(), data});
            location = kInMemoryLocation;
            offset = 0;
        }
        return STATUS_OK;
    };
}

bool InMemoryInitializers::TooLargeToInline() const
{
    const auto total{std::accumulate(entries_.begin(), entries_.end(), std::size_t{0},
        [](std::size_t sum, const Entry& entry) { return sum + entry.data.size(); })};
    return total >= kMaxInlineBytes;
}

void InMemoryInitializers::Retain()
{
    if (!storage_.empty()) {
        return;
    }
    storage_.reserve(entries_.size());
    for (auto& entry : entries_) {
        // new[] without () leaves the buffer uninitialized; it is overwritten by the copy.
        auto& buffer{storage_.emplace_back(new std::byte[entry.data.size()])};
        std::copy(entry.data.begin(), entry.data.end(), buffer.get());
        entry.data = {buffer.get(), entry.data.size()};
    }
}

void InMemoryInitializers::Register(migraphx::onnx_options& onnx_options) const
{
    for (const auto& [name, data] : entries_) {
        SetExternalInitializer(onnx_options, name, data);
    }
}

}  // namespace mgx_ep
