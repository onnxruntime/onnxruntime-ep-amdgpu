// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compile against the same ORT headers/library as the plugin. Pass the full
// path of the staged AMDGPU library. Requires one visible HIP GPU.
#include <onnxruntime_cxx_api.h>
#include <array>
#include <filesystem>
#include <future>
#include <iostream>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using Options = std::unordered_map<std::string, std::string>;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// ONNX Constant returning one float. Session construction alone registers
// the device allocators, without any model weights.
constexpr std::array<uint8_t, 96> graph{
      0x08, 0x0a, 0x12, 0x01, 0x61, 0x3a, 0x53, 0x0a, 0x38, 0x12, 0x06, 0x76, 0x61, 0x6c, 0x75, 0x65,
      0x73, 0x22, 0x08, 0x43, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x2a, 0x24, 0x0a, 0x05, 0x76,
      0x61, 0x6c, 0x75, 0x65, 0x2a, 0x18, 0x08, 0x01, 0x10, 0x01, 0x42, 0x0c, 0x63, 0x6f, 0x6e, 0x73,
      0x74, 0x5f, 0x74, 0x65, 0x6e, 0x73, 0x6f, 0x72, 0x4a, 0x04, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x01,
      0x04, 0x12, 0x01, 0x62, 0x62, 0x14, 0x0a, 0x06, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x12, 0x0a,
      0x0a, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x15};
}

int main(int argc, char** argv) try {
    check(argc == 2 || argc == 3, "Supply the AMDGPU plugin path and optional registration name");
    const char* name = argc == 3 ? argv[2] : "AMDGPUExecutionProvider";
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "hip_budget");
    env.RegisterExecutionProviderLibrary(name, std::filesystem::path(argv[1]).c_str());
    std::vector<Ort::ConstEpDevice> devices;
    for (auto device : env.GetEpDevices())
        if (std::string_view(device.EpName()) == name)
            devices.push_back(device);
    check(devices.size() == 1, "Expected one AMDGPU device");

    auto configure = [&](Ort::SessionOptions& options, const Options& opts) {
        Options provider;
        for (const auto& [key, value] : opts) {
            if (key.starts_with("genai.model_budget.") || key == "session.use_env_allocators")
                options.AddConfigEntry(key.c_str(), value.c_str());
            else
                provider.emplace(key, value);
        }
        options.AppendExecutionProvider_V2(env, devices, provider);
    };
    auto session = [&](const Options& opts) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2);
        configure(options, opts);
        return Ort::Session(env, graph.data(), graph.size(), options);
    };
    auto reject = [&](const Options& opts, const char* reason = "") {
        try {
            auto invalid = session(opts);
        } catch (const Ort::Exception& e) {
            check(std::string_view(e.what()).find(reason) != std::string_view::npos, e.what());
            return;
        }
        throw std::runtime_error("Invalid HIP budget request was accepted");
    };

    Options a{{"profile", "hip"},
              {"genai.model_budget.id", std::string(32, 'a')},
              {"genai.model_budget.bytes", "1048576"}, {"genai.model_budget.chunk", "512"},
              {"genai.model_budget.context", "2048"}, {"genai.model_budget.batch", "1"}};
    Options b = a;
    b["genai.model_budget.id"] = std::string(32, 'b');
    // Equal limits alone must not make distinct model IDs share a ledger.
    auto conflict = a;
    conflict["prefill_workspace_reserve_mb"] = "32";
    reject(conflict, "conflicts with model budget");
    conflict.erase("prefill_workspace_reserve_mb");
    conflict["qmoe_expert_gpu_budget_mb"] = "64";
    reject(conflict, "conflicts with model budget");
    conflict = a;
    conflict["genai.model_budget.workspace"] = "1024";
    reject(conflict);
    conflict = a;
    conflict["session.use_env_allocators"] = "1";
    reject(conflict, "require session allocators");
    for (auto profile : {"auto", "migraphx", "directx"}) {
        Options mixed = a;
        mixed["profile"] = profile;
        reject(mixed, "explicitly selected HIP device");
    }
    Options unavailable = a;
    unavailable["device_id"] = "9999";
    reject(unavailable, "matching HIP device");
    for (auto profile : {"5", "HiP"}) {
        Options alias = a;
        alias["profile"] = profile;
        auto temporary = session(alias);
    }
    for (auto profile : {"auto", "hip", "5"}) {
        Options webnn = a;
        webnn["profile"] = profile;
        webnn["model_fw"] = "webnn";
        reject(webnn, "does not support WebNN");
    }
    for (auto key : {"genai.model_budget.bytes", "genai.model_budget.chunk", "genai.model_budget.context",
                     "genai.model_budget.batch", "genai.model_budget.id"}) {
        Options partial = a;
        partial.erase(key);
        reject(partial);
        partial[key] = "invalid";
        reject(partial);
    }
    // Saving the optimized graph happens after the budget owner is registered.
    // The plugin is a file, so a path below it cannot be opened for writing.
    const auto invalid_output = std::filesystem::absolute(argv[1]) / "optimized.onnx";
    try {
        Ort::SessionOptions options;
        configure(options, a);
        options.SetOptimizedModelFilePath(invalid_output.c_str());
        Ort::Session invalid(env, graph.data(), graph.size(), options);
        throw std::runtime_error("Graph saved to an invalid output directory");
    } catch (const Ort::Exception& e) {
        check(e.GetOrtErrorCode() != ORT_INVALID_PROTOBUF && e.GetOrtErrorCode() != ORT_EP_FAIL, e.what());
    }
    auto exercise = [&] {
        auto owner = session(a);
        reject(a);
        auto other = session(b);
        auto ordinary = session({{"profile", "hip"}});
        Options joined{{"profile", "hip"}, {"genai.model_budget.id", a.at("genai.model_budget.id")}};
        auto mismatch = joined;
        mismatch["genai.model_budget.chunk"] = "1024";
        reject(mismatch);
        auto sub = session(joined);
        auto info = devices.front().GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
        Ort::Allocator state(owner, info), output(sub, info), second(other, info), normal(ordinary, info);
        auto used = [](Ort::Allocator& allocator) {
            return std::stoull(allocator.GetStats().GetKeyValuePairs().at("InUse"));
        };
        auto baseline = used(state);
        auto baselineB = used(second);
        void* weight = output.Reserve(819200);
        check(weight && used(state) == baseline + 819200, "Initializer escaped the model budget");
        auto stats = output.GetStats().GetKeyValuePairs();
        check(stats.at("Limit") == a.at("genai.model_budget.bytes") &&
              std::stoull(stats.at("MaxInUse")) >= baseline + 819200, "Missing budget counters");
        output.Free(weight);
        // Allocating through the ORT wrapper uses the same model account
        // whether this is a state or graph session.
        auto* temporary = output.Alloc(819200);
        check(temporary != nullptr, "Workspace could not use its allowance");
        output.Free(temporary);
        auto* x = state.Reserve(4096);
        // Allocate an output tensor on an actual ORT worker, without setting
        // any thread-local account there. Transfer it to the caller for free.
        struct Request {
            Ort::Allocator& allocator;
            std::thread::id caller;
            std::promise<Ort::Value> result;
        } request{output, std::this_thread::get_id(), {}};
        auto result = request.result.get_future();
        Ort::RunOptions run;
        Ort::Value constant{nullptr};
        const char* output_name = "values";
        sub.RunAsync(run, nullptr, nullptr, 0, &output_name, &constant, 1,
            [](void* data, OrtValue**, size_t, OrtStatus* status) {
                auto& req = *static_cast<Request*>(data);
                try {
                    Ort::ThrowOnError(status);
                    check(std::this_thread::get_id() != req.caller, "Expected an ORT worker");
                    const int64_t shape[] = {2048};
                    req.result.set_value(Ort::Value::CreateTensor<float>(req.allocator, shape, 1));
                } catch (...) {
                    req.result.set_exception(std::current_exception());
                }
            }, &request);
        auto y = result.get();
        auto* plain = normal.Alloc(16384);
        check(x && y.IsTensor() && plain, "Allocation failed");
        check(used(state) == baseline + 12288 && used(output) == used(state) &&
              used(second) == baselineB, "Session accounts were not isolated");
        void* oversize{};
        try { oversize = state.Reserve(1048576); } catch (const Ort::Exception&) {}
        check(!oversize, "Limit was ignored");
        auto* z = second.Alloc(1048576);
        check(z && used(second) == baselineB + 1048576, "Other model failed");
        std::thread cleanup([&] { state.Free(x); second.Free(z); });
        cleanup.join();
        y = Ort::Value{nullptr};
        normal.Free(plain);
        check(used(state) == baseline && used(second) == baselineB, "Charges survived free");
    };
    exercise();
    Options stale{{"profile", "hip"}, {"genai.model_budget.id", a.at("genai.model_budget.id")}};
    reject(stale);
    std::swap(a, b);
    // Recreate the accounts in reverse order after both owners have gone.
    exercise();
    std::cerr << "HIP budget allocator isolation passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
