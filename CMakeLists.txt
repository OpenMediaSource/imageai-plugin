cmake_minimum_required(VERSION 3.16)

project(imageai-plugin VERSION 0.2.5 LANGUAGES C CXX)

# AI image plugin for ImageViewer: inference-based super-resolution, restoration
# and denoising, loaded out-of-process by ivplugin-host. The contract lives in
# image-plugin-sdk (a git submodule) and this repository implements it; nothing
# here is linked into ImageViewer, and ImageViewer's portable package carries
# neither this library nor its models.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(UNIX)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(MSVC)
    # Match ImageViewer's static CRT: the plugin is shipped as a portable
    # download and must not depend on an app-local MSVCP/VCRUNTIME.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(/utf-8 /W4)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()

# --- Contract (image-plugin-sdk) ---------------------------------------------
# The submodule is the single declaration site for the plugin ABI, the opcode
# and config space and the AI model manifest. IMAGEAI_SDK_DIR exists so a local
# SDK commit that this plugin needs can be built against before it is pushed.
set(IMAGEAI_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/image-plugin-sdk"
    CACHE PATH "image-plugin-sdk checkout to build against")
if(NOT EXISTS "${IMAGEAI_SDK_DIR}/include/imageplugin/plugin.h")
    message(FATAL_ERROR
        "image-plugin-sdk is missing at ${IMAGEAI_SDK_DIR}.\n"
        "Run: git submodule update --init --recursive\n"
        "or pass -DIMAGEAI_SDK_DIR=<path to an image-plugin-sdk checkout>")
endif()
add_subdirectory(${IMAGEAI_SDK_DIR} ${CMAKE_CURRENT_BINARY_DIR}/image-plugin-sdk
    EXCLUDE_FROM_ALL)

# --- Inference engine (ONNX Runtime) ----------------------------------------
# Optional on purpose: the registry, the tiling math and the wire protocol must
# build and test on a machine that has no runtime, and every AI call then answers
# IVP_STATUS_NOT_AVAILABLE instead of failing to link. Tools/fetch_onnxruntime.ps1
# populates the default location with the release assets (doc/imageai-plan.md §28);
# the headers and the licence texts are what the repository itself carries. The
# other three platforms fetch their trees at build time (§25.3) and pass
# -DIMAGEAI_ORT_DIR.
set(IMAGEAI_ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "ONNX Runtime distribution (headers + runtime library)")
if(IMAGEAI_ORT_DIR AND EXISTS "${IMAGEAI_ORT_DIR}/include/onnxruntime_cxx_api.h")
    set(IMAGEAI_WITH_ORT ON)
else()
    set(IMAGEAI_WITH_ORT OFF)
    # "No runtime at all" is a supported configuration (a clone before the fetch
    # script, the deliberate no-engine CI job). "Binaries but no headers" is not: it
    # means a fetch landed the .so/.dll without the include/ tree, and the honest
    # answer is an error here. Before this check, the v0.2.4 release run built three
    # engine-less bundles and only failed later, at the 「was the runtime staged」
    # assert - which says nothing about why.
    foreach(_probe libonnxruntime.so onnxruntime.dll)
        if(EXISTS "${IMAGEAI_ORT_DIR}/${_probe}")
            message(FATAL_ERROR
                "imageai: ${IMAGEAI_ORT_DIR} has ${_probe} but no include/"
                "onnxruntime_cxx_api.h, so the engine would be switched off and the "
                "bundle would ship without it. The release assets carry only the "
                "binaries; run tools/fetch_onnxruntime.ps1 (it copies the tracked "
                "headers in) or point -DIMAGEAI_ORT_DIR at a complete tree.")
        endif()
    endforeach()
    message(STATUS
        "imageai: no ONNX Runtime at ${IMAGEAI_ORT_DIR}; building without an "
        "inference engine (run tools/fetch_onnxruntime.ps1, then reconfigure)")
endif()

# --- Core (no OS plugin entry, unit-testable) --------------------------------
# Kept separate from the shared library so the registry, the tiling math and the
# perf snapshot can be tested headlessly, without a sandbox and without a GPU.
add_library(imageai_core STATIC
    src/ai_ops.cpp
    src/backend_null.cpp
    src/model_registry.cpp
    src/perf_registry.cpp
    src/plugin_paths.cpp
    src/sha256.cpp
)
target_include_directories(imageai_core PUBLIC src)
target_link_libraries(imageai_core PUBLIC ImagePluginSdk)
if(UNIX)
    target_link_libraries(imageai_core PUBLIC ${CMAKE_DL_LIBS})
endif()

if(IMAGEAI_WITH_ORT)
    # Exactly one backend implementation is linked: backend_null.cpp compiles
    # itself out when a real engine is present, so CreateAiBackend() has a single
    # definition in every configuration.
    target_sources(imageai_core PRIVATE src/backend_ort.cpp)
    target_compile_definitions(imageai_core PUBLIC IMAGEAI_WITH_ORT=1)
    target_include_directories(imageai_core PRIVATE "${IMAGEAI_ORT_DIR}/include")
endif()

# --- Out-of-process plugin shared library (ABI v1, SDK 1.5.0) ----------------
add_library(imageai_plugin SHARED
    src/imageai_plugin_entry.cpp
)
target_compile_definitions(imageai_plugin PRIVATE
    IVP_PLUGIN_BUILD
    IMAGEAI_PLUGIN_VERSION="${PROJECT_VERSION}")
target_link_libraries(imageai_plugin PRIVATE imageai_core)
set_target_properties(imageai_plugin PROPERTIES OUTPUT_NAME "imageai_plugin")

if(IMAGEAI_WITH_ORT)
    # The sandbox starts in an arbitrary working directory, so the runtime has to
    # sit beside the plugin for the loader's "own directory" candidate to hit.
    if(WIN32)
        set(IMAGEAI_ORT_RUNTIME "${IMAGEAI_ORT_DIR}/onnxruntime.dll")
    elseif(APPLE)
        set(IMAGEAI_ORT_RUNTIME "${IMAGEAI_ORT_DIR}/libonnxruntime.dylib")
    else()
        set(IMAGEAI_ORT_RUNTIME "${IMAGEAI_ORT_DIR}/libonnxruntime.so")
    endif()

    # Everything the runtime itself loads at session time. DirectML is its own
    # DLL and onnxruntime_providers_shared ships with the CPU package; a bundle
    # that carries onnxruntime.dll without them installs fine and then fails at
    # the first session, which is the worst place to find out.
    set(IMAGEAI_RUNTIME_FILES "")
    if(EXISTS "${IMAGEAI_ORT_RUNTIME}")
        list(APPEND IMAGEAI_RUNTIME_FILES "${IMAGEAI_ORT_RUNTIME}")
    endif()
    foreach(_extra DirectML.dll onnxruntime_providers_shared.dll)
        if(EXISTS "${IMAGEAI_ORT_DIR}/${_extra}")
            list(APPEND IMAGEAI_RUNTIME_FILES "${IMAGEAI_ORT_DIR}/${_extra}")
        endif()
    endforeach()

    # The tree ships without its binaries now (doc/imageai-plan.md §28): a clone has
    # the headers and the pin but not onnxruntime.dll until the fetch script runs.
    # Configure and the link both still succeed, because the plugin loads the runtime
    # by name instead of linking an import library - so the miss would only surface at
    # the first session. Say it here, where it is cheap to fix.
    if(NOT EXISTS "${IMAGEAI_ORT_RUNTIME}")
        message(WARNING
            "imageai: ${IMAGEAI_ORT_DIR} has the headers but no "
            "${IMAGEAI_ORT_RUNTIME}; the build will succeed and every AI call will "
            "answer IVP_STATUS_NOT_AVAILABLE. Run tools/fetch_onnxruntime.ps1, then "
            "reconfigure.")
    endif()

    # One helper for every target that has to find the runtime from its own directory:
    # the plugin, the smoke test and the compare tool. Defined even when the list is
    # empty, because the call sites below also run on a tree that has the headers but
    # not the DLL (a clone before tools/fetch_onnxruntime.ps1) - there an undefined
    # command is a configure error, not the warning the block above just printed.
    function(imageai_stage_runtime target)
        foreach(_file IN LISTS IMAGEAI_RUNTIME_FILES)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_file}" "$<TARGET_FILE_DIR:${target}>"
                COMMENT "Staging the inference runtime next to ${target}"
                VERBATIM)
        endforeach()
    endfunction()
    imageai_stage_runtime(imageai_plugin)
endif()

# --- Headless unit tests ----------------------------------------------------
option(IMAGEAI_BUILD_TESTS "Build the headless unit tests" ON)
if(IMAGEAI_BUILD_TESTS)
    enable_testing()
    add_executable(imageai_core_test tests/ai_core_test.cpp)
    target_link_libraries(imageai_core_test PRIVATE imageai_core)
    add_test(NAME imageai_core_test COMMAND imageai_core_test)
    if(IMAGEAI_WITH_ORT)
        # Makes the in-process acceptance test actually run; without an engine it
        # prints why it was skipped instead.
        set_tests_properties(imageai_core_test PROPERTIES
            ENVIRONMENT "IMAGEAI_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/models")
    endif()

    # End-to-end check of the built library through the plugin ABI, which is the
    # only path the unit test cannot reach (struct sizes, roles, manifest flags).
    # It needs a model to do anything: without one it reports a skipped check.
    add_executable(imageai_smoke tools/ai_smoke.cpp)
    target_link_libraries(imageai_smoke PRIVATE ImagePluginSdk)
    add_dependencies(imageai_smoke imageai_plugin)
    if(IMAGEAI_WITH_ORT)
        # The plugin loads the runtime from its own directory; running any of these
        # from the build tree must find the staged copies as well.
        imageai_stage_runtime(imageai_core_test)
        imageai_stage_runtime(imageai_smoke)
    endif()
    add_test(NAME imageai_smoke
        COMMAND imageai_smoke "$<TARGET_FILE:imageai_plugin>"
            --models "${CMAKE_CURRENT_SOURCE_DIR}/tests/models")
    # Same check through the denoise opcode, named explicitly because auto-selection
    # prefers super-resolution (that is what the test above has always exercised).
    # `denoise-gauss3` is a 3x3 kernel, so the seam is byte-exact there: a wrong
    # opcode or a 1:1 output size taken from `scale = 0` shows up immediately.
    add_test(NAME imageai_smoke_denoise
        COMMAND imageai_smoke "$<TARGET_FILE:imageai_plugin>"
            --models "${CMAKE_CURRENT_SOURCE_DIR}/tests/models"
            --model denoise-gauss3)
    # And once more through the restore opcode. Denoise and restore share one 1:1
    # path and differ only in the opcode and the weight, so `restore-sharp3` is the
    # same 3x3 fixture with a sharpening kernel: the seam assertion stays
    # byte-exact, and a restore run that quietly used the denoise weight - or never
    # reached `IVP_OP_AI_RESTORE` - fails here instead of shipping untested.
    add_test(NAME imageai_smoke_restore
        COMMAND imageai_smoke "$<TARGET_FILE:imageai_plugin>"
            --models "${CMAKE_CURRENT_SOURCE_DIR}/tests/models"
            --model restore-sharp3)

    # Real-image diagnostic: reads a PPM, optionally adds deterministic noise and
    # reports the PSNR of the shipped weights together with a tiled/whole
    # comparison. Not a test - it needs a photograph and a human to look at the
    # panels - so it is never registered with ctest.
    if(IMAGEAI_WITH_ORT)
        add_executable(imageai_compare tools/ai_compare.cpp)
        target_link_libraries(imageai_compare PRIVATE imageai_core)
        imageai_stage_runtime(imageai_compare)

        # A refusal is a legitimate table row, not a test failure, so the `no fit`
        # case is gated by `TestBudgetedFixedFixture` in the unit test instead: CTest
        # would have to invert the exit code, which makes any six exit look like a
        # pass. These two entries cover the other two cells - `fits` and the shrunk
        # plan (`64->28`) - where exit 0 is the honest expectation.
        # 6 rows: the five fixtures plus `restore-sharp3`. The count is part of the
        # assertion on purpose - a fixture that silently stops being listed (a
        # broken manifest section, a renamed file) is exactly what this catches -
        # but it moves by one whenever a fixture is added, so update it deliberately
        # (fixtures 1..5 -> 6 when restore-sharp3 landed, doc 27).
        #
        # All three entries need `tests/models` to exist at configure time: with no
        # fixtures the table is legitimately empty ("0 row(s)"), so the row-count
        # assertion would fail for a reason that has nothing to do with the code. A
        # checkout that never ran tools/make_test_model.py gets these skipped
        # with a note; CI generates the fixtures before configuring on every job
        # that can open a model, so the gate is never silently narrowed there.
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/models/models.conf")
            add_test(NAME imageai_compare_budget_fits
                COMMAND imageai_compare --synth 96x64 --all-models --vram 1024)
            set_tests_properties(imageai_compare_budget_fits PROPERTIES
                ENVIRONMENT "IMAGEAI_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/models"
                PASS_REGULAR_EXPRESSION "6 row\\(s\\), 0 failure\\(s\\)")
            add_test(NAME imageai_compare_budget_shrink
                COMMAND imageai_compare --synth 96x64 --all-models --vram 16)
            set_tests_properties(imageai_compare_budget_shrink PROPERTIES
                ENVIRONMENT "IMAGEAI_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/models"
                PASS_REGULAR_EXPRESSION "64->28")
            # `--no-whole` has no verdict to assert (it compares nothing), so the gate
            # is that the rows still run and say why the comparison is missing (CTest's
            # exit check already covers "a row failed"); a flag that silently claimed
            # `exact` would not print this column value at all. Row count is left to
            # imageai_compare_budget_fits, which owns it and moves when fixtures do.
            add_test(NAME imageai_compare_no_whole
                COMMAND imageai_compare --synth 96x64 --all-models --vram 1024 --no-whole)
            set_tests_properties(imageai_compare_no_whole PROPERTIES
                ENVIRONMENT "IMAGEAI_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/models"
                PASS_REGULAR_EXPRESSION "n/a \\(--no-whole\\)")
            # `vram_mb` is calibrated by reading this line, so its disappearance or a
            # change of scope wording has to break something. The assertion is the
            # scope ("tiled pass only"), not the megabytes: a peak measured on a
            # different machine is a different number, and a test that fixed it would
            # be a test of this developer's RAM.
            add_test(NAME imageai_compare_peak
                COMMAND imageai_compare --synth 96x64 --op denoise --no-whole)
            set_tests_properties(imageai_compare_peak PROPERTIES
                ENVIRONMENT "IMAGEAI_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/models"
                PASS_REGULAR_EXPRESSION
                    "peak *: [0-9]+ MB working set, tiled pass only")
        else()
            message(STATUS "tests/models/models.conf is absent: skipping the "
                "imageai_compare budget tests (run tools/make_test_model.py --out "
                "tests/models, then re-configure)")
        endif()

        # Two entries below share the same 275 MB weight and the same photograph:
        # the PSNR table (doc 26.2 / 28) and the seam tolerance (doc 26.3 / 29).
        # Both are skipped unless the pair is on disk - a checkout that only ran
        # tools/make_test_model.py has no 275 MB blob and no reason to fetch one.
        set(IMAGEAI_RESTORE_WEIGHT
            "${CMAKE_CURRENT_SOURCE_DIR}/model/nafnet-gopro.onnx")
        set(IMAGEAI_RESTORE_PHOTO
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/photo320.ppm")

        # The seam threshold: `--inset 16` throws away the band the tiler pads
        # itself, so what is left is seam and only seam. Recorded worst step is 40
        # at tile 128 / halo 16 (doc 26.3); 48 is that plus a fifth, because the
        # same float graph on another BLAS can move by a step or two without
        # anything being wrong. A halo that stops covering the network's reach
        # misses by hundreds, so the margin does not blunt the gate.
        if(EXISTS "${IMAGEAI_RESTORE_WEIGHT}" AND EXISTS "${IMAGEAI_RESTORE_PHOTO}")
            add_test(NAME imageai_restore_seam
                COMMAND imageai_compare --op restore --model nafnet-gopro
                    --tile 128 --halo 16 --inset 16 --max-step 48
                    --in "${IMAGEAI_RESTORE_PHOTO}")
            set_tests_properties(imageai_restore_seam PROPERTIES
                ENVIRONMENT "IMAGEAI_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/model"
                TIMEOUT 600
                PASS_REGULAR_EXPRESSION "seam *: within tolerance")
        endif()

        # The quality table: tools/restore_baseline.py reproduces the recorded PSNR
        # per degenerate case and fails when any of them drifts by more than the
        # tolerance, which is the point - replacing the weight or moving to another
        # ONNX Runtime must re-earn these numbers rather than inherit them.
        find_package(Python3 COMPONENTS Interpreter QUIET)
        # Found is not enough, and neither is preferring one: this machine carries
        # two interpreters, and the one CMake picks (D:/Python/install) has neither
        # numpy nor onnxruntime while the one on PATH has both. So take the first
        # candidate that can actually import both. A test that cannot import its
        # dependency never measured anything, and its red would say nothing about
        # the weight, so it is not registered at all rather than registered failing.
        set(IMAGEAI_BASELINE_PYTHON "")
        set(IMAGEAI_BASELINE_CANDIDATES "")
        if(Python3_Interpreter_FOUND)
            list(APPEND IMAGEAI_BASELINE_CANDIDATES "${Python3_EXECUTABLE}")
        endif()
        find_program(IMAGEAI_BASELINE_PATH_PYTHON NAMES python3 python)
        if(IMAGEAI_BASELINE_PATH_PYTHON)
            list(APPEND IMAGEAI_BASELINE_CANDIDATES
                "${IMAGEAI_BASELINE_PATH_PYTHON}")
        endif()
        foreach(candidate IN LISTS IMAGEAI_BASELINE_CANDIDATES)
            if(NOT IMAGEAI_BASELINE_PYTHON)
                execute_process(
                    COMMAND "${candidate}" -c "import numpy, onnxruntime"
                    RESULT_VARIABLE IMAGEAI_BASELINE_IMPORT_RESULT
                    OUTPUT_QUIET ERROR_QUIET)
                if(IMAGEAI_BASELINE_IMPORT_RESULT EQUAL 0)
                    set(IMAGEAI_BASELINE_PYTHON "${candidate}")
                endif()
            endif()
        endforeach()

        if(IMAGEAI_BASELINE_PYTHON
           AND EXISTS "${IMAGEAI_RESTORE_WEIGHT}"
           AND EXISTS "${IMAGEAI_RESTORE_PHOTO}")
            add_test(NAME imageai_restore_baseline
                COMMAND "${IMAGEAI_BASELINE_PYTHON}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/restore_baseline.py"
                    --weight "${IMAGEAI_RESTORE_WEIGHT}"
                    --in "${IMAGEAI_RESTORE_PHOTO}")
            set_tests_properties(imageai_restore_baseline PROPERTIES
                TIMEOUT 900
                PASS_REGULAR_EXPRESSION "baseline: ok")
        else()
            message(STATUS "restore baseline test skipped: interpreter "
                "'${IMAGEAI_BASELINE_PYTHON}' (empty when none of "
                "${IMAGEAI_BASELINE_CANDIDATES} can import numpy and onnxruntime). "
                "Fetch the weight with tools/fetch_models.ps1, then re-configure.")
        endif()
    endif()
endif()

# --- Release bundle ---------------------------------------------------------
# Published from this repository alone: ImageViewer's green package deliberately
# carries no plugin, no license and no weights, so nothing here is copied into it
# and nothing here depends on the app repository.
if(WIN32)
    set(IMAGEAI_PACKAGE_PLATFORM "windows")
    # `-A arm64` arrives as lowercase "arm64" and MATCHES is case sensitive, so the
    # bundle from the windows-11-arm runner was named `...-win-x64-<ver>.zip` - the
    # same name the x64 job writes. The v0.2.4 run therefore lost one of the two in
    # the merged artifact download and the publish step reported the arm64 zip as
    # missing, which is the only reason the mislabelling was visible at all.
    string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" IMAGEAI_GENERATOR_PLATFORM_LOWER)
    if(IMAGEAI_GENERATOR_PLATFORM_LOWER MATCHES "^arm64")
        set(IMAGEAI_PACKAGE_ARCH "win-arm64")
    else()
        set(IMAGEAI_PACKAGE_ARCH "win-x64")
    endif()
elseif(APPLE)
    set(IMAGEAI_PACKAGE_PLATFORM "macos")
    if(CMAKE_OSX_ARCHITECTURES)
        list(LENGTH CMAKE_OSX_ARCHITECTURES IMAGEAI_OSX_ARCH_COUNT)
        if(IMAGEAI_OSX_ARCH_COUNT GREATER 1)
            message(FATAL_ERROR
                "macOS packaging supports one architecture at a time: build "
                "arm64 and x86_64 separately instead of "
                "CMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}")
        endif()
        set(IMAGEAI_OSX_ARCH "${CMAKE_OSX_ARCHITECTURES}")
    else()
        set(IMAGEAI_OSX_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    string(TOLOWER "${IMAGEAI_OSX_ARCH}" IMAGEAI_OSX_ARCH_LOWER)
    if(IMAGEAI_OSX_ARCH_LOWER MATCHES "^(arm64|aarch64)$")
        set(IMAGEAI_PACKAGE_ARCH "macos-arm64")
    else()
        set(IMAGEAI_PACKAGE_ARCH "macos-x64")
    endif()
else()
    set(IMAGEAI_PACKAGE_PLATFORM "linux")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64)$")
        set(IMAGEAI_PACKAGE_ARCH "linux-arm64")
    else()
        set(IMAGEAI_PACKAGE_ARCH "linux-x64")
    endif()
endif()
# The two runtimes are not interchangeable: the DirectML build is larger and
# needs a GPU/driver, the CPU build runs anywhere. Same plugin binary, so the
# bundle name has to say which runtime it carries - otherwise a user installs
# the "same" package twice and gets two different capabilities.
set(IMAGEAI_PACKAGE_VARIANT "")
if(EXISTS "${IMAGEAI_ORT_DIR}/DirectML.dll")
    set(IMAGEAI_PACKAGE_VARIANT "-dml")
endif()
set(IMAGEAI_PACKAGE_NAME
    "imageai-plugin-${IMAGEAI_PACKAGE_ARCH}-${PROJECT_VERSION}${IMAGEAI_PACKAGE_VARIANT}")

add_custom_target(package_imageai_plugin
    COMMAND ${CMAKE_COMMAND}
        "-DPLUGIN_FILE=$<TARGET_FILE:imageai_plugin>"
        "-DORT_DIR=${IMAGEAI_ORT_DIR}"
        "-DPLATFORM=${IMAGEAI_PACKAGE_PLATFORM}"
        "-DOUTPUT_ROOT=${CMAKE_BINARY_DIR}/dist"
        "-DPACKAGE_NAME=${IMAGEAI_PACKAGE_NAME}"
        "-DVERSION=${PROJECT_VERSION}"
        "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/package.cmake"
    DEPENDS imageai_plugin
    COMMENT "Package the imageai plugin release bundle"
    VERBATIM)