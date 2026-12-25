# imageai-plugin

Inference-based image operations for [ImageViewer](https://github.com/OpenMediaSource/ImageViewer),
loaded as an out-of-process plugin: super-resolution, restoration and denoising
today, with matting / inpainting / segmentation / captioning reserved in the
contract.

The plugin never runs inside the app. ImageViewer spawns `ivplugin-host` per
plugin instance and only sees the C ABI from
[`image-plugin-sdk`](https://github.com/OpenMediaSource/image-plugin-sdk), so a
model that crashes the sandbox cannot take the viewer down with it.

## Status

| Thing | State |
|---|---|
| Contract (`IVP_OP_AI_*`, `IvpAiConfig`, `IVP_OP_QUERY_MODELS`, `ai.h`) | implemented, `sdk-v1.5.0` |
| Plugin ABI entry, dispatch, model manifest, perf snapshot | implemented |
| Tile padding / crop / alpha handling | implemented and unit tested |
| Inference backend | ONNX Runtime CPU EP (`src/backend_ort.cpp`); DirectML/Core ML/Vulkan are reported as unsupported |
| Matting / inpaint / segment / caption | reserved, not advertised |

A build without the runtime (`third_party/onnxruntime` missing) links
`backend_null.cpp` instead and stays deliberately inert: it advertises zero
supported backends, so `IVP_OP_QUERY_MODELS` reports every model as unavailable
with a reason and the host never offers an AI action that cannot run.

## Layout

```text
CMakeLists.txt              core static library + plugin shared library + tests + package target
src/
  imageai_plugin_entry.cpp  ivPluginGetApiV1, dispatch, query opcodes, timing
  ai_backend.h              the inference seam (exactly one implementation is linked)
  backend_null.cpp          the "no engine" backend (compiled only without ONNX Runtime)
  backend_ort.cpp           ONNX Runtime CPU backend: loader, session LRU, RGBA<->tensor
  ai_ops.h/.cpp             config validation and one tile: pad -> run -> crop
  model_registry.h/.cpp     models.conf parsing and the IVP_OP_QUERY_MODELS blob
  perf_registry.h/.cpp      IVP_OP_QUERY_PERF aggregates
  plugin_paths.h/.cpp       where models.conf and the runtime library live
tests/ai_core_test.cpp      headless tests: manifest, tiling, perf, real inference
tools/fetch_onnxruntime.ps1 fetch the ONNX Runtime distribution from NuGet
tools/make_test_model.py    generate the tiny 2x ONNX fixture used by the tests
tools/ai_smoke.cpp          end-to-end check of the built library through the plugin ABI
cmake/package.cmake         release bundle
cmake/plugins.conf.example  how ImageViewer's manifest refers to this plugin
cmake/models.conf.example   the model manifest format
doc/imageai-plan.md         P0/P1/P2 plan, the SDK contract rationale and P0 status
```

## Build

```bash
git submodule update --init --recursive

# ONNX Runtime (git-ignored, ~110 MB package -> headers + one runtime library)
pwsh tools/fetch_onnxruntime.ps1            # win-x64 cpu, 1.20.1
pwsh tools/fetch_onnxruntime.ps1 -Platform linux-x64

cmake -S . -B build-win-x64 -G "Visual Studio 17 2022" -A x64
cmake --build build-win-x64 --config Release
ctest --test-dir build-win-x64 -C Release --output-on-failure
```

Single-config generators (`Ninja`, `Unix Makefiles`) work the same way; set
`CMAKE_BUILD_TYPE=Release` there. Separate build directories per
generator/architecture, as in ImageViewer.

Without `third_party/onnxruntime` the configure step prints a status line and
builds the engine-less variant (still valid: it answers `NOT_AVAILABLE` and
reports no backend). The runtime is copied next to the plugin and the test
binaries after each build, because the sandbox starts in an arbitrary working
directory and the loader only searches the module directory.

`-DIMAGEAI_ORT_DIR=<path>` points at another distribution.
`-DIMAGEAI_SDK_DIR=<path>` builds against a local SDK checkout instead of the
submodule, which is how a contract change is validated before it is tagged.
`-DIMAGEAI_BUILD_TESTS=OFF` skips the tests.

### Tests

`imageai_core_test` is the headless unit test. With an engine and a model it also
runs one real inference (`TestOrtAcceptance`), and says so when it cannot:

```bash
python tools/make_test_model.py --out tests/models    # 2x nearest fixture, ~400 B
ctest --test-dir build-win-x64 -C Release             # both tests
```

`imageai_smoke` is the end-to-end counterpart: it loads the built library through
`ivPluginGetApiV1`, checks the ABI and the manifest, then compares a two-tile pass
with a real halo against one untiled pass, byte for byte.

```bash
imageai_smoke build-win-x64/Release/imageai_plugin.dll --models tests/models
```

## Contract in one screen

| Opcode | Buffers | Notes |
|---|---|---|
| `IVP_OP_AI_SUPERRES` (11) | `[0]` input tile, `[1]` output tile | RGBA8, `IvpAiConfig.scale` 2 or 4 |
| `IVP_OP_AI_RESTORE` (12) | same | same size out |
| `IVP_OP_AI_DENOISE` (13) | same | same size out |
| `IVP_OP_QUERY_MODELS` (18) | `[0]` `IVP_FORMAT_BYTES` | `IvpAiModelHeader` + records |
| `IVP_OP_QUERY_PERF` (10) | `[0]` `IVP_FORMAT_BYTES` | aggregates only in P0 |

Decisions that shape the rest of the code:

- **The host owns tiling.** One tile per `INVOKE`; the plugin sees no index, no
  neighbour and no progress state. Cancellation is the host simply not sending
  the next tile, which needs no protocol change and cannot hang a sandbox.
- **The plugin owns padding.** `IvpAiConfig::overlap` (or the model default)
  says how far the receptive field reaches; `ai_ops.cpp` pads by edge
  replication, runs the padded tile and crops the result back, so tiles never
  show a seam and the host does not have to know a single model detail.
- **Geometry is queryable.** Set `IVP_BUFFER_FLAG_QUERY_SIZE` on the output
  descriptor to get the target size of an upscaled tile without transferring
  pixels.
- **RGBA8 only.** A 16-bit or HDR input is rejected rather than silently
  down-converted; alpha travels in the same tile and is expected to pass through
  the backend untouched.
- **Separate opcodes from `IVP_OP_SCALE`.** Plugin selection is per opcode by
  manifest priority, so sharing an opcode with the GL implementation would make
  "AI or Anime4K" impossible to express.

## Models

`<plugin dir>/models/models.conf` (or `$IMAGEAI_MODELS_DIR/models.conf`) lists
what is installed; see `cmake/models.conf.example`. Weights are not in this
repository and not in the plugin binary: they ship as a separate archive in the
same release and stay user-replaceable.

Only commercially usable licenses may be bundled: no `CC BY-NC`, no
research-only weights. Such models can still be dropped in by hand — the
manifest simply records their license.

## Install into ImageViewer

Merge the `[imageai]` section from `cmake/plugins.conf.example` into
`<app>/plugins/plugins.conf`. The AI opcodes can be written by name
(`op.ai_superres=30`) or numerically (`op.11=30`). ImageViewer's portable package
carries no plugin, no license and no weights — this repository publishes all
three.

## Package

```bash
cmake --build build-win-x64 --config Release --target package_imageai_plugin
# -> build-win-x64/dist/imageai-plugin-win-x64-<version>.zip
```

## License

GPL-3.0, see `COPYING`. Model weights carry their own licenses; see
`doc/imageai-plan.md` section 6.
