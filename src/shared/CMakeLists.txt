# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(plugin-ep-utils STATIC
        common/constants.h
        common/dynamic_library.h
        common/endian.h
        common/enumerate.h
        common/env_var.h
        common/force_inline.h
        common/helper.cc
        common/make_string.h
        common/murmurhash3.cc
        common/murmurhash3.h
        common/ort_api_version.h
        common/ort_graph_to_proto.cc
        common/ort_graph_to_proto.h
        common/parse_string.h
        common/path_string.h
        common/plugin_ep_utils.cc
        common/plugin_ep_utils.h
        common/provider_options.h
        common/provider_options_utils.h
        common/telemetry.cc
        common/telemetry.h)

if(WIN32)
    target_sources(plugin-ep-utils
        PUBLIC
            common/platform/windows/dynamic_library.cc
            common/platform/windows/env_var.cc
            common/platform/windows/env_var.h
            common/platform/windows/telemetry.cc)
else()
    target_sources(plugin-ep-utils
        PUBLIC
            common/platform/linux/dynamic_library.cc
            common/platform/linux/env_var.cc
            common/platform/linux/env_var.h
            common/platform/linux/telemetry.cc)
endif()

target_link_libraries(plugin-ep-utils PUBLIC onnxruntime::onnxruntime
        fmt::fmt Microsoft.GSL::GSL range-v3::range-v3 onnx protobuf::libprotobuf)

if(NOT WIN32)
    target_link_libraries(plugin-ep-utils PUBLIC ${CMAKE_DL_LIBS})
endif()

target_include_directories(plugin-ep-utils PUBLIC
        ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/common)

# hip-shared (HIP allocator/data transfer/stream + HIP runtime file list) is used by
# both the AMDGPU wrapper and the MIGraphX backend.
if(USE_AMDGPU OR USE_MIGRAPHX)

    add_library(hip-shared STATIC
        hip/allocator.cc
        hip/allocator.h
        hip/capture_lock.cc
        hip/capture_lock.h
        hip/data_transfer.cc
        hip/data_transfer.h
        hip/stream_support.cc
        hip/stream_support.h
        hip/utils.cc
        hip/utils.h)

    # On Windows this is always the AMD (rocclr/clang) HIP platform. ROCm's
    # hip-config.cmake otherwise probes it by running `hipconfig --platform`,
    # which fails when the ROCm install path contains spaces (e.g.
    # "C:\Program Files\AMD\ROCm") and silently falls back to the nvidia
    # config -- leaving hip::amdhip64 without its release properties.
    if(WIN32 AND NOT DEFINED HIP_PLATFORM)
        set(HIP_PLATFORM "amd" CACHE STRING "HIP platform")
    endif()

    find_package(hip REQUIRED)
    target_link_libraries(hip-shared PUBLIC plugin-ep-utils hip::host)
    if(WIN32)
        get_property(_amdhip64_location TARGET hip::amdhip64 PROPERTY IMPORTED_LOCATION_RELEASE)
        if(NOT _amdhip64_location)
            message(FATAL_ERROR
                "hip::amdhip64 has no IMPORTED_LOCATION_RELEASE. The HIP package at "
                "'${hip_DIR}' did not load its AMD release targets (HIP_PLATFORM="
                "'${HIP_PLATFORM}'). Check that a valid AMD ROCm install is being "
                "found and that HIP_PLATFORM resolves to 'amd'.")
        endif()
        cmake_path(GET _amdhip64_location PARENT_PATH _hip_path)
        foreach(_file
            amdhip64_7.dll
            amd_comgr_3.dll
            amd_comgr0702.dll
            amd_comgr0714.dll
            amd_comgr0714.pdb
            amd_comgr0715.dll
            amd_comgr0715.pdb
            amd_comgr0716.dll
            amd_comgr0716.pdb
            amd_comgr0718.dll
            amd_comgr0718.pdb
            hiprtc0702.dll
            hiprtc0714.dll
            hiprtc0714.pdb
            hiprtc0715.dll
            hiprtc0715.pdb
            hiprtc0716.dll
            hiprtc0716.pdb
            hiprtc0718.dll
            hiprtc0718.pdb
            hiprtc-builtins0702.dll
            hiprtc-builtins0714.dll
            hiprtc-builtins0714.pdb
            hiprtc-builtins0715.dll
            hiprtc-builtins0715.pdb
            hiprtc-builtins0716.dll
            hiprtc-builtins0716.pdb
            hiprtc-builtins0718.dll
            hiprtc-builtins0718.pdb)
            set(_source "${_hip_path}/${_file}")
            if (EXISTS "${_source}")
                list(APPEND _hip_files "${_source}")
            endif()
        endforeach()
        set(CACHE{HIP_FILES} TYPE INTERNAL VALUE ${_hip_files})
    endif()

endif()
