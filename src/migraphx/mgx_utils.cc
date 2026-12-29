// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <future>
#include <iostream>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <gsl/span>
#include <gsl/util>

#include "common/murmurhash3.h"

#include "mgx_in_memory_initializers.h"
#include "mgx_utils.h"
#include "ort_trt_int8_cal_table.fbs.h"

namespace mgx_ep {

namespace {

bool ContainsByName(const std::vector<Ort::ConstValueInfo>& value_infos, std::string_view name) {
    const auto filtered_value_infos{GetValueInfos(value_infos)};
    return ranges::find_if(value_infos, [&name](const auto& value_info) {
        return value_info.GetName() == name;
    }) != value_infos.end();
}

bool IsGraphInput(const Ort::ConstGraph& graph, const std::string_view name) {
    return ContainsByName(graph.GetInputs(), name);
}

bool IsGraphInitializer(const Ort::ConstGraph& graph, const std::string_view name) {
    return ContainsByName(graph.GetInitializers(), name);
}

bool CanEvalShapeGeneral(const Ort::ConstGraph& graph, const Ort::ConstNode& node) {
    if (node.GetOperatorType() != "Shape") {
        for (const auto& value_info : GetValueInfos(node.GetInputs())) {
            const auto name{value_info.GetName()};
            if (IsGraphInitializer(graph, name)) {
                continue;
            }
            if (IsGraphInput(graph, name)) {
                return false;
            }
            const auto& [input_node, _]{value_info.GetProducerNode()};
            if (input_node == nullptr) {
                return false;
            }
            if (input_node.GetOperatorType() == "Shape") {
                continue;
            }
            if (CanEvalShapeGeneral(graph, input_node)) {
                continue;
            }
            return false;
        }
    }
    return true;
}
}  // namespace

bool CanEvalNodeArgument(const Ort::ConstGraph& graph, const Ort::ConstNode& node, const std::vector<size_t>& indices ) {
    const auto value_infos{GetValueInfos(node.GetInputs())};
    return ranges::all_of(indices,
        [&](const auto& index) {
            const auto value_info{value_infos[index]};
            const auto name{value_info.GetName()};
            if (IsGraphInitializer(graph, name)) {
                return true;
            }
            if (IsGraphInput(graph, name)) {
                return false;
            }
            const auto& [input_node, _]{value_info.GetProducerNode()};
            if (input_node == nullptr) {
                return false;
            }
            return CanEvalShapeGeneral(graph, input_node);
        });
}

float ConvertSinglePrecisionIEEE754ToFloat(unsigned long value) {
    const auto s{static_cast<int>(value >> 31) & 1};
    const auto e{static_cast<int>((value & 0x7f800000) >> 23) - 127};
    int p{-1};
    double m{};
    for (int i{}; i < 23; ++i) {
        m += (value >> (23 - i - 1) & 1) * pow(2.0, p--);
    }
    return static_cast<float>((s ? -1 : 1) * pow(2.0, e) * (m + 1.0));
}

bool ReadDynamicRange(const fs::path& path, const bool is_native_calibration_table, Map<float>& dynamic_ranges)
try {
    const auto length{fs::file_size(path)};
    std::ifstream ifs{path, std::ios::binary | std::ios::in};
    if (!ifs) {
        return false;
    }
    const auto data{std::make_unique<char[]>(length)};
    ifs.read(data.get(), static_cast<std::streamsize>(length));
    ifs.close();
    if (is_native_calibration_table) {
        // read MIGraphX generated calibration table
        std::istringstream ss{data.get()};
        std::string version;
        std::getline(ss, version, ':');
        auto pos{version.find("MGX-")};
        if (pos == std::string::npos) {
            // check for the native TensorRT generated calibration table
            pos = version.find("TRT-");
        }
        if (pos != std::string::npos) {
            std::string line;
            while (std::getline(ss, line)) {
                std::istringstream ls{line};
                std::string token;
                std::getline(ls, token, ':');
                std::string name{token};
                std::getline(ls, token, ':');
                unsigned long scale_int{std::strtoul(token.c_str(), nullptr, 16)};
                float scale_float{ConvertSinglePrecisionIEEE754ToFloat(scale_int)};
                dynamic_ranges[name] = scale_float * 127.0f;
            }
        } else {
            throw std::runtime_error{path.string() + ": not a MIGraphX-generated calibration table"};
        }
    } else {
        // read ONNXRuntime generated calibration table
        const auto flat_table{flatbuffers::GetRoot<CalTableFlatBuffers::TrtTable>(data.get())};
        const auto flat_dict{flat_table->dict()};
        for (size_t i = 0; i < flat_dict->size(); ++i) {
            const auto index{static_cast<flatbuffers::uoffset_t>(i)};
            const auto& elem{flat_dict->Get(index)};
            dynamic_ranges[elem->key()->str()] = std::stof(elem->value()->str());
        }
    }
    return true;
} catch (const std::exception&) {
    return false;
}

std::string GenerateGraphId(const Ort::ConstGraph& graph)
{
    hash::Value value = {0, 0, 0, 0};

    if (fs::path path{graph.GetModelPath()}; path.has_filename()) {
        const auto model_name{path.filename().string()};
        auto repeated_model_name{model_name};
        for (auto i{model_name.length()}; i > 0 && i < 500; i += model_name.length()) {
            repeated_model_name += model_name;
        }
        hash::Hash(value, repeated_model_name);
    }
    const auto inputs{GetValueInfos(graph.GetInputs())};
    for (const auto& node : inputs) {
        hash::Hash(value, node.GetName());
        hash::Hash(value, static_cast<size_t>(node.TypeInfo().GetTensorTypeAndShapeInfo().GetElementType()));
    }
    hash::Hash(value, inputs.size());

    for (const auto& node : GetKahnsVariantTopologicalSortedNodes(graph)) {
        auto node_outputs{GetValueInfos(node.GetOutputs())};
        hash::Hash(value, node_outputs.size());
        for (const auto& output : node_outputs) {
            hash::Hash(value, output.GetName());
        }
        auto node_inputs{GetValueInfos(node.GetInputs())};
        hash::Hash(value, node_inputs.size());
        for (const auto& input : node_inputs) {
            hash::Hash(value, input.GetName());
            hash::Hash(value, input.TypeInfo().GetTensorTypeAndShapeInfo().GetShape());
            hash::Hash(value, static_cast<size_t>(input.TypeInfo().GetTensorTypeAndShapeInfo().GetElementType()));
        }
    }

#if defined(_WIN32)
    hash::Hash(value, "WINDOWS");
#elif defined(__linux__)
    hash::Hash(value, "LINUX");
#endif

    return hash::ToHex(value);
}

namespace {

// Positional reads from a file. Each hashing thread opens its own instance: concurrent reads
// through one synchronous Windows handle are serialized.
class ReadOnlyFile {
public:
    explicit ReadOnlyFile(const fs::path& path)
    {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
#else
        file_ = open(path.c_str(), O_RDONLY);
#endif
    }

    ~ReadOnlyFile()
    {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
        }
#else
        if (file_ >= 0) {
            close(file_);
        }
#endif
    }

    ReadOnlyFile(const ReadOnlyFile&) = delete;
    ReadOnlyFile& operator=(const ReadOnlyFile&) = delete;

    // Fills all of `buffer` (at most 4 GB) from `offset`.
    bool Read(std::uint64_t offset, gsl::span<std::byte> buffer) const
    {
#ifdef _WIN32
        OVERLAPPED position{};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD count{};
        return handle_ != INVALID_HANDLE_VALUE
            && ReadFile(handle_, buffer.data(), static_cast<DWORD>(buffer.size()), &count, &position)
            && count == buffer.size();
#else
        while (!buffer.empty()) {
            const auto count{pread(file_, buffer.data(), buffer.size(), static_cast<off_t>(offset))};
            if (count <= 0) {
                return false;
            }
            buffer = buffer.subspan(static_cast<std::size_t>(count));
            offset += static_cast<std::uint64_t>(count);
        }
        return true;
#endif
    }

private:
#ifdef _WIN32
    HANDLE handle_{INVALID_HANDLE_VALUE};
#else
    int file_{-1};
#endif
};

// Hashes memory ranges and file regions in fixed-size chunks in parallel, then folds the chunk
// digests in order, so the result is independent of the thread count. Every fold carries the
// whole 128-bit state: hash::Hash seeds each step with only the first 32 bits of the running value.
class ContentHasher {
public:
    void Add(gsl::span<const std::byte> bytes) { segments_.push_back({bytes, {}, 0, bytes.size()}); }

    void Add(std::string_view text) { Add(gsl::as_bytes(gsl::span<const char>{text.data(), text.size()})); }

    bool AddFileRegion(const fs::path& path, std::uint64_t offset, std::optional<std::uint64_t> length)
    {
        std::error_code ec;
        const auto file_size{fs::file_size(path, ec)};
        if (ec || offset > file_size || length.value_or(0) > file_size - offset) {
            return false;
        }
        segments_.push_back({{}, path, offset, length.value_or(file_size - offset)});
        return true;
    }

    // std::nullopt when a file region cannot be read. The added memory must still be alive.
    std::optional<hash::Value> Finish() const
    {
        std::vector<Chunk> chunks;
        for (std::size_t index{}; index < segments_.size(); ++index) {
            const auto size{segments_[index].size};
            for (std::uint64_t offset{}; offset < size; offset += kChunkBytes) {
                chunks.push_back({index, offset, std::min(kChunkBytes, size - offset)});
            }
        }
        std::vector<hash::Value> digests(chunks.size());
        std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false};
        const auto workers{std::min({std::size_t{std::max(1U, std::thread::hardware_concurrency())},
            kMaxWorkers, chunks.size()})};
        {
            // std::async futures join on destruction, also when this thread's share throws.
            std::vector<std::future<void>> helpers;
            for (std::size_t worker{1}; worker < workers; ++worker) {
                helpers.push_back(std::async(std::launch::async,
                    [&] { HashChunks(chunks, digests, next, failed); }));
            }
            HashChunks(chunks, digests, next, failed);
            for (auto& helper : helpers) {
                helper.get();
            }
        }
        if (failed) {
            return std::nullopt;
        }

        hash::Value state{};
        auto digest{digests.cbegin()};
        for (const auto& segment : segments_) {
            hash::Value size_digest{};
            hash::murmur3::x86_128(&segment.size, sizeof segment.size, 0, size_digest.data());
            Fold(state, size_digest);
            for (std::uint64_t offset{}; offset < segment.size; offset += kChunkBytes) {
                Fold(state, *digest++);
            }
        }
        return state;
    }

private:
    static constexpr std::uint64_t kChunkBytes{std::uint64_t{4} << 20};
    // Reading external data from the page cache gets slower past about 8 threads, and each thread
    // holds a chunk-sized buffer; in-memory hashing showed no gain beyond it either.
    static constexpr std::size_t kMaxWorkers{8};

    struct Segment {
        gsl::span<const std::byte> memory;  // unused for file regions
        fs::path file;                      // empty for memory ranges
        std::uint64_t offset;
        std::uint64_t size;
    };

    struct Chunk {
        std::size_t segment;
        std::uint64_t offset;
        std::uint64_t size;
    };

    void HashChunks(const std::vector<Chunk>& chunks, std::vector<hash::Value>& digests,
        std::atomic<std::size_t>& next, std::atomic<bool>& failed) const
    {
        std::vector<std::byte> buffer;
        const fs::path* open_path{};
        std::optional<ReadOnlyFile> file;
        for (auto index{next++}; index < chunks.size() && !failed; index = next++) {
            const auto& [segment_index, offset, size]{chunks[index]};
            const auto& segment{segments_[segment_index]};
            gsl::span<const std::byte> bytes;
            if (segment.file.empty()) {
                bytes = segment.memory.subspan(offset, size);
            } else {
                if (open_path == nullptr || *open_path != segment.file) {
                    file.emplace(segment.file);
                    open_path = &segment.file;
                }
                buffer.resize(size);
                if (!file->Read(segment.offset + offset, buffer)) {
                    failed = true;
                    return;
                }
                bytes = buffer;
            }
            hash::murmur3::x86_128(bytes.data(), bytes.size(), 0, digests[index].data());
        }
    }

    static void Fold(hash::Value& state, const hash::Value& digest)
    {
        std::array<std::uint32_t, 2 * std::tuple_size_v<hash::Value>> block{};
        std::copy(state.begin(), state.end(), block.begin());
        std::copy(digest.begin(), digest.end(), block.begin() + state.size());
        hash::murmur3::x86_128(block.data(), sizeof block, 0, state.data());
    }

    std::vector<Segment> segments_;
};

std::optional<std::uint64_t> ParseExternalDataNumber(const std::string& text)
{
    std::uint64_t value{};
    const auto end{text.data() + text.size()};
    if (const auto [ptr, ec] = std::from_chars(text.data(), end, value); ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}

// Hashes the data of every initializer the graph, or a subgraph in its attributes, keeps in an
// external data file: the proto only carries the file location, which new weights may reuse.
bool AddExternalFileData(ContentHasher& hasher, const ONNX_NAMESPACE::GraphProto& graph,
    const fs::path& external_data_dir)
{
    for (const auto& tensor : graph.initializer()) {
        if (tensor.data_location() != ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL) {
            continue;
        }
        std::string location;
        std::optional<std::uint64_t> offset{0};
        std::optional<std::uint64_t> length;
        for (const auto& entry : tensor.external_data()) {
            if (entry.key() == "location") {
                location = entry.value();
            } else if (entry.key() == "offset") {
                offset = ParseExternalDataNumber(entry.value());
            } else if (entry.key() == "length") {
                length = ParseExternalDataNumber(entry.value());
                if (!length) {
                    return false;
                }
            }
        }
        if (location == InMemoryInitializers::kLocation) {
            continue;
        }
        fs::path path{ToPathString(location)};
        if (path.is_relative()) {
            path = external_data_dir / path;
        }
        if (!offset || !hasher.AddFileRegion(path, *offset, length)) {
            return false;
        }
    }
    for (const auto& node : graph.node()) {
        for (const auto& attribute : node.attribute()) {
            if (attribute.has_g() && !AddExternalFileData(hasher, attribute.g(), external_data_dir)) {
                return false;
            }
            for (const auto& subgraph : attribute.graphs()) {
                if (!AddExternalFileData(hasher, subgraph, external_data_dir)) {
                    return false;
                }
            }
        }
    }
    return true;
}

}  // namespace

std::optional<std::string> GenerateProgramContentId(std::string_view onnx_string,
    const ONNX_NAMESPACE::ModelProto& model_proto, const InMemoryInitializers& in_memory_initializers,
    const fs::path& external_data_dir, std::string_view options)
{
    ContentHasher hasher;
    hasher.Add(options);
    hasher.Add(onnx_string);
    for (const auto& [name, data] : in_memory_initializers.Entries()) {
        hasher.Add(name);
        hasher.Add(data);
    }
    if (!AddExternalFileData(hasher, model_proto.graph(), external_data_dir)) {
        return std::nullopt;
    }
    const auto value{hasher.Finish()};
    if (!value) {
        return std::nullopt;
    }
    return hash::ToHex(*value);
}

}  // namespace mgx_ep
