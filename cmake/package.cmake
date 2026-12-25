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
# the plugin.
if(DEFINED RUNTIME_FILE AND RUNTIME_FILE)
    if(NOT EXISTS "${RUNTIME_FILE}")
        message(FATAL_ERROR "RUNTIME_FILE does not exist: '${RUNTIME_FILE}'")
    endif()
    file(COPY "${RUNTIME_FILE}" DESTINATION "${_stage}")
    file(SHA256 "${RUNTIME_FILE}" _runtime_hash)
    get_filename_component(_runtime_name "${RUNTIME_FILE}" NAME)
    file(APPEND "${_stage}/SHA256SUMS.txt"
        "${_runtime_hash}  ${_runtime_name}\n")
endif()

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
