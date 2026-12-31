# Assembles and zips the plugin's own release bundle.
#
# Run through the package_imageai_plugin target:
#   cmake --build <build-dir> --config Release --target package_imageai_plugin
#
# The bundle is layered under <app>/plugins/imageai/ and carries an inactive
# plugins.conf.example, because ImageViewer may already have a plugins.conf the
# user has to merge instead of overwrite. Weights are not built here: models/ is
# created empty with an example manifest, and the model zips are attached to the
# same release separately.

if(NOT DEFINED PLUGIN_FILE OR NOT EXISTS "${PLUGIN_FILE}")
    message(FATAL_ERROR "PLUGIN_FILE is missing or does not exist: '${PLUGIN_FILE}'")
endif()
if(NOT DEFINED OUTPUT_ROOT OR NOT DEFINED PACKAGE_NAME OR NOT DEFINED SOURCE_DIR)
    message(FATAL_ERROR "OUTPUT_ROOT, PACKAGE_NAME and SOURCE_DIR are required")
endif()

set(_stage "${OUTPUT_ROOT}/${PACKAGE_NAME}")
file(REMOVE_RECURSE "${_stage}")
file(MAKE_DIRECTORY "${_stage}")
file(MAKE_DIRECTORY "${_stage}/models")

file(COPY "${PLUGIN_FILE}" DESTINATION "${_stage}")
file(COPY "${SOURCE_DIR}/README.md" DESTINATION "${_stage}")
file(COPY "${SOURCE_DIR}/COPYING" DESTINATION "${_stage}")
file(COPY "${SOURCE_DIR}/cmake/plugins.conf.example" DESTINATION "${_stage}")
file(COPY "${SOURCE_DIR}/cmake/models.conf.example" DESTINATION "${_stage}/models")

file(SHA256 "${PLUGIN_FILE}" _plugin_hash)
get_filename_component(_plugin_name "${PLUGIN_FILE}" NAME)
file(WRITE "${_stage}/SHA256SUMS.txt" "${_plugin_hash}  ${_plugin_name}\n")

# The engine is a separate runtime library the plugin loads from its own
# directory at run time. Without it the bundle installs fine and then answers
# NOT_AVAILABLE for every call, so it ships in the same zip and is hashed with
# the plugin. ORT_DIR names the distribution the build used; every runtime DLL it
# carries is copied, because onnxruntime.dll alone cannot open a DirectML session
# (the provider and its shared library are separate files).
#
# On Linux the payload is not one file either: libonnxruntime.so plus the
# provider shared objects, and some distributions name the library with a version
# suffix. The glob keeps the ELF bundles honest without hard-coding a SONAME,
# while the explicit names below stay for the Windows payload.
set(_runtime_files "")
if(DEFINED RUNTIME_FILE AND RUNTIME_FILE)
    list(APPEND _runtime_files "${RUNTIME_FILE}")
endif()
if(DEFINED ORT_DIR AND ORT_DIR)
    foreach(_name onnxruntime.dll DirectML.dll onnxruntime_providers_shared.dll
            libonnxruntime.dylib)
        if(EXISTS "${ORT_DIR}/${_name}")
            list(APPEND _runtime_files "${ORT_DIR}/${_name}")
        endif()
    endforeach()
    file(GLOB _ort_elf_libraries LIST_DIRECTORIES false
        "${ORT_DIR}/libonnxruntime*.so" "${ORT_DIR}/libonnxruntime*.so.*")
    list(APPEND _runtime_files ${_ort_elf_libraries})
endif()
list(REMOVE_DUPLICATES _runtime_files)
if(NOT _runtime_files)
    message(WARNING
        "no inference runtime was found in ORT_DIR='${ORT_DIR}'; the bundle "
        "will not be able to load a model")
endif()

foreach(_file IN LISTS _runtime_files)
    file(COPY "${_file}" DESTINATION "${_stage}")
    file(SHA256 "${_file}" _runtime_hash)
    get_filename_component(_runtime_name "${_file}" NAME)
    file(APPEND "${_stage}/SHA256SUMS.txt"
        "${_runtime_hash}  ${_runtime_name}\n")
endforeach()

set(_archive "${OUTPUT_ROOT}/${PACKAGE_NAME}.zip")
file(REMOVE "${_archive}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E tar cf "${_archive}" --format=zip "${PACKAGE_NAME}"
    WORKING_DIRECTORY "${OUTPUT_ROOT}"
    RESULT_VARIABLE _tar_result
    ERROR_VARIABLE _tar_error)
if(NOT _tar_result EQUAL 0)
    message(FATAL_ERROR "packaging failed: ${_tar_error}")
endif()

message(STATUS "Wrote ${_archive}")
