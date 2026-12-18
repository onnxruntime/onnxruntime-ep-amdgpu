# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(amdgpu-ep MODULE
        gpu_allocator.cc
        gpu_allocator.h
        gpu_data_transfer.cc
        gpu_data_transfer.h
        gpu_ep.cc
        gpu_ep.h
        gpu_ep_ctx.cc
        gpu_ep_ctx.h
        gpu_factory.cc
        gpu_factory.h
        gpu_info.cc
        gpu_info.h
        gpu_interop.cc
        gpu_interop.h       
        gpu_stream_support.cc
        gpu_stream_support.h)

target_link_libraries(amdgpu-ep PRIVATE plugin-ep-utils flatbuffers hip-shared)

# ORT probes provider DLLs by loading them and looking for the legacy GetProvider
# export. amdgpu-ep uses the plugin EP API instead, so the probe unloads it without
# calling CreateEpFactories. Delay-load HIP so this discovery-only path does not
# initialize the process-lifetime HIP runtime.
if(MSVC)
    target_link_options(amdgpu-ep PRIVATE "/DELAYLOAD:amdhip64_7.dll")
    target_link_libraries(amdgpu-ep PRIVATE delayimp)
endif()

# Expose USE_HIP / USE_DML / USE_MIGRAPHX so the source can gate the optional backend
# loads and route away from backends that are not built.
target_compile_definitions(amdgpu-ep PRIVATE $<$<BOOL:${USE_HIP}>:USE_HIP>)
target_compile_definitions(amdgpu-ep PRIVATE $<$<BOOL:${USE_DML}>:USE_DML>)
target_compile_definitions(amdgpu-ep PRIVATE $<$<BOOL:${USE_MIGRAPHX}>:USE_MIGRAPHX>)

# Only the header-only mgx_options.h (provider option names) is used from the
# MIGraphX backend sources, and only when the MIGraphX backend is built
# (gpu_ep.cc includes it under USE_MIGRAPHX).
if(USE_MIGRAPHX)
    target_include_directories(amdgpu-ep PRIVATE
            ${PROJECT_SOURCE_DIR}/src/migraphx)
endif()

# The directml-ep target only exists when USE_DML is on (Windows)
if(USE_DML)
    target_include_directories(amdgpu-ep PRIVATE
            $<TARGET_PROPERTY:directx-ep,INTERFACE_INCLUDE_DIRECTORIES>)
endif()

if(WIN32)
    set_property(TARGET amdgpu-ep APPEND_STRING
            PROPERTY LINK_FLAGS /DEF:${PROJECT_SOURCE_DIR}/src/shared/symbols.def)
    install(TARGETS amdgpu-ep
            DESTINATION ".")
    install(FILES $<TARGET_PDB_FILE:amdgpu-ep>
            DESTINATION "." OPTIONAL)

    # Ship the HIP runtime with the wrapper itself (it queries the ASIC via HIP),
    # independent of whether the MIGraphX backend is built.
    deploy_hip_runtime(amdgpu-ep)

else()
    set_property(TARGET amdgpu-ep APPEND_STRING
            PROPERTY LINK_FLAGS "-Xlinker --version-script=${PROJECT_SOURCE_DIR}/src/shared/version_script.lds -Xlinker --gc-sections")
    install(TARGETS amdgpu-ep
            DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

add_version_info(
        TARGET amdgpu-ep
        DESCRIPTION "AMD GPU Execution Provider - ONNX Runtime plugin"
        PRODUCT "GPU Plugin EP")
