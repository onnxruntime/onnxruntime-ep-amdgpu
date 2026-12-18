# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# deploy_hip_runtime(<target>)
#
# Copies the HIP runtime DLLs collected in HIP_FILES (amdhip64, amd_comgr, hiprtc,
# see src/shared/CMakeLists.txt) next to <target> after build and installs them
# beside it. Windows only: HIP_FILES is only populated there.
function(deploy_hip_runtime target)
    if(NOT WIN32)
        return()
    endif()
    set(_install_files "")
    foreach(_file ${HIP_FILES})
        add_custom_command(TARGET ${target}
            POST_BUILD
            COMMAND ${CMAKE_COMMAND} -P ${PROJECT_SOURCE_DIR}/cmake/CopyIfExists.cmake "${_file}" "$<TARGET_FILE_DIR:${target}>")
        cmake_path(GET _file FILENAME _name)
        list(APPEND _install_files "$<TARGET_FILE_DIR:${target}>/${_name}")
    endforeach()
    if(_install_files)
        install(FILES ${_install_files}
                DESTINATION "." OPTIONAL)
    endif()
endfunction()
