# # --- Handle config.h generation *a la* ./configure ----------------------------

# include(CheckIncludeFile)
# include(CheckFunctionExists)

# CHECK_INCLUDE_FILE("alloca.h" HAVE_ALLOCA_H)

# set(INFERNAL_DATE "Sep 2023")
# set(INFERNAL_COPYRIGHT "Copyright (C) 2023 Howard Hughes Medical Institute.")
# set(INFERNAL_LICENSE  "Freely distributed under the BSD open source license.")
# set(INFERNAL_VERSION "0.49")
# set(INFERNAL_URL "http://bioeasel.org/")

# configure_file(config.h.cmake config.h)
# file(READ ${CMAKE_CURRENT_BINARY_DIR}/config.h CONFIG_H)

# message(DEBUG "-- Show configuration ")
# message(DEBUG "HAVE_ALLOCA_H: ${HAVE_ALLOCA_H}")
# message(DEBUG "-- Dumping config.h --")
# message(DEBUG "${CONFIG_H}")
# message(DEBUG "-- End config.h --")

# set(INFERNAL_PATCHED_SOURCES
#     ${INFERNAL_PATCHED_SOURCES}
#     ${CMAKE_CURRENT_BINARY_DIR}/config.h
# )

# --- Manually declare required sources only -----------------------------------

set(CUHMM_SOURCE_DIR
    "${PROJECT_SOURCE_DIR}/vendor/cu_hpc_hmmer"
)

set(CUHMM_SOURCES   
    impl_cuda/cuBck.cu
    impl_cuda/cuBck.h
    impl_cuda/cuBias.cu
    impl_cuda/cuBias.h
    impl_cuda/cuFilter.cu
    impl_cuda/cuFilter.h
    impl_cuda/cuFwd.cu
    impl_cuda/cuFwd.h
    impl_cuda/cuMSV.cu
    impl_cuda/cuMSV.h
    impl_cuda/cuVit.cu
    impl_cuda/cuVit.h
    impl_cuda/oprofile.cu
    impl_cuda/oprofile.h
    impl_cuda/cuda_helpers.cuh
    impl_cuda/cudamacro.h
    impl_cuda/cu_slot.c
    impl_cuda/cu_slot.h
    impl_cuda/numa_helpers.c
    impl_cuda/numa_helpers.h
    impl_cuda/utils.c
    impl_cuda/utils.h
    impl_cuda/global.h

    cu_hpc_utils.c
    cu_hpc_utils.h
    hpc_globals.h
    hpc_stream.c
    hpc_stream.h
    p7_pipeline_tail.c
)

# --- Copy/patch source files if needed ----------------------------------------

foreach(_file IN ITEMS ${CUHMM_SOURCES})
    if(EXISTS ${PROJECT_SOURCE_DIR}/patches/${_file}.patch)
        if(NOT EXISTS ${CUHMM_SOURCE_DIR}/${_file})
            add_custom_command(
                OUTPUT
                    ${_file}
                COMMENT
                    "Creating ${_file}"
                COMMAND
                    cmake -E touch ${CMAKE_CURRENT_BINARY_DIR}/empty.txt
                COMMAND
                    ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/src/scripts/apply_patch.py
                        --input ${CMAKE_CURRENT_BINARY_DIR}/empty.txt
                        --patch ${PROJECT_SOURCE_DIR}/patches/${_file}.patch
                        --output ${CMAKE_CURRENT_BINARY_DIR}/${_file}
                DEPENDS
                    ${PROJECT_SOURCE_DIR}/patches/${_file}.patch
            )
        else()
            add_custom_command(
                OUTPUT
                    ${_file}
                COMMENT
                    "Patching ${_file}"
                COMMAND
                    ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/src/scripts/apply_patch.py
                        --input ${CUHMM_SOURCE_DIR}/${_file}
                        --patch ${PROJECT_SOURCE_DIR}/patches/${_file}.patch
                        --output ${CMAKE_CURRENT_BINARY_DIR}/${_file}
                DEPENDS
                    ${CUHMM_SOURCE_DIR}/${_file}
                    ${PROJECT_SOURCE_DIR}/patches/${_file}.patch
            )
        endif()
    else()
        add_custom_command(
            OUTPUT
                ${_file}
            COMMENT
                "Copying ${_file}"
            COMMAND
                cmake -E copy ${CUHMM_SOURCE_DIR}/${_file} ${CMAKE_CURRENT_BINARY_DIR}/${_file}
            DEPENDS
                ${CUHMM_SOURCE_DIR}/${_file}
        )
    endif()
    set(CUHMM_PATCHED_SOURCES ${CUHMM_PATCHED_SOURCES} ${CMAKE_CURRENT_BINARY_DIR}/${_file})
endforeach()

# --- Build libcuhmm with copied/patched sources ----------------------------

add_library(libcuhmm ${CUHMM_PATCHED_SOURCES})
target_include_directories(libcuhmm PUBLIC ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_BINARY_DIR}/impl_cuda)
target_include_directories(libcuhmm PUBLIC ${PyHMMER_INCLUDE_DIRS})
target_include_directories(libcuhmm PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(libcuhmm PUBLIC ${PyHMMER_LIBRARIES})
set_target_properties(libcuhmm PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_definitions(libcuhmm PUBLIC USE_S16X2_VERSION)

# # --- Install shared libraries & headers if required ---------------------------

# if(DEFINED PYHMMER_CUDA_INSTALL_LIBS_DIR)
#     install(TARGETS libinfernal DESTINATION "${SKBUILD_PLATLIB_DIR}/${PYHMMER_CUDA_INSTALL_LIBS_DIR}")
#     if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
#         set_target_properties(libinfernal PROPERTIES INSTALL_RPATH "@loader_path/")
#     else()
#         set_target_properties(libinfernal PROPERTIES INSTALL_RPATH "\$ORIGIN/")
#     endif()
#     cmake_path(APPEND SKBUILD_PLATLIB_DIR "${PYHMMER_CUDA_INSTALL_LIBS_DIR}" "include" "libinfernal" OUTPUT_VARIABLE INCLUDE_DEST_FOLDER)
#     foreach(_file IN ITEMS ${INFERNAL_PATCHED_SOURCES})
#          cmake_path(GET _file EXTENSION LAST_ONLY _ext)
#          if(_ext STREQUAL ".h")
#             cmake_path(RELATIVE_PATH _file BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" OUTPUT_VARIABLE _local)
#             cmake_path(GET _local PARENT_PATH _dest)
#             install(FILES "${_file}" DESTINATION "${INCLUDE_DEST_FOLDER}/${_dest}")
#          endif()
#     endforeach()
# endif()
