// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <mutex>
#include <shared_mutex>

namespace hip {

// While any stream in the process is capturing a hipGraph, HIP rejects device-wide
// synchronization and work that implicitly orders against the legacy (null) stream
// (hipDeviceSynchronize, synchronous hipMemcpy, ...), and it invalidates the capture
// in progress. Sessions share one process, so a capture in one session must not
// overlap such work in another (e.g. a MIGraphX compile, which does both).
//
// Hold CaptureExclusiveLock for the whole capture sequence and CaptureSharedLock around
// any capture-unsafe HIP work. The lock is not recursive: never take one while
// holding the other on the same thread.
std::shared_mutex& CaptureMutex() noexcept;

[[nodiscard]] inline std::unique_lock<std::shared_mutex> CaptureExclusiveLock() {
    return std::unique_lock{CaptureMutex()};
}

[[nodiscard]] inline std::shared_lock<std::shared_mutex> CaptureSharedLock() {
    return std::shared_lock{CaptureMutex()};
}

}  // namespace hip
