// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "hip/capture_lock.h"

namespace hip {

std::shared_mutex& CaptureMutex() noexcept {
    static std::shared_mutex mutex;
    return mutex;
}

}  // namespace hip
