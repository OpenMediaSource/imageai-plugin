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
| Inference backend | ONNX Runtime CPU EP (`src/backend_ort.cpp`), plus the DirectML EP **when the loaded runtime exports it**; `IVP_AI_BACKEND_AUTO` picks the fastest of those two, and falls back to the CPU with a reason when DirectML refuses the graph. FP16 needs DirectML, so it never falls back. Core ML / Vulkan are reported as unsupported |
| Manifest `backends` | What the manifest was measured on, not a promise: the plugin reports `backends` ∩ `SupportedBackends()` and appends "manifest declares X; this build runs Y" when it had to trim |
| Manifest constraints | `min_width`/`min_height`/`max_width`/`max_height` are enforced against the padded tile the engine actually sees |
| Weight integrity | `sha256` in the manifest is verified when the registry loads; a mismatch marks the model uninstalled with a reason instead of serving pixels |
| Warmup | `IvpAiConfig.warmup` runs one extra inference on a freshly created session (cost, not pixels) |
| Matting / inpaint / segment / caption | reserved, not advertised |

ONNX Runtime is not in the repository: `third_party/onnxruntime` (cpu) and
`third_party/onnxruntime-dml` (DirectML) carry only the headers and the licence
texts, and the binaries (~44 MB of DLLs and import libraries on win-x64 alone) are
assets of the `runtime-v2` release - all four plugin platforms: win-x64 (cpu and
dml), win-arm64, linux-x64 and linux-arm64. `third_party/runtime.conf` pins every
one of them by sha256 and size, and `tools/fetch_onnxruntime.ps1` downloads them -
pinned release first, NuGet second, and the pin decides whether the bytes are
accepted. A build pointed at a tree
without its runtime (a fresh clone, a stale `-DIMAGEAI_ORT_DIR`, or a tree deleted
before configuring) links `backend_null.cpp` when the headers are absent too; with
headers but no DLL it links the real backend and stays deliberately inert at run
time: it advertises zero supported backends, so `IVP_OP_QUERY_MODELS` reports every
model as unavailable with a reason and the host never offers an AI action that
cannot run. Configure prints a warning in that state.

## Layout

```text
CMakeLists.txt              core static library + plugin shared library + tests + package target
src/
  imageai_plugin_entry.cpp  ivPluginGetApiV1, dispatch, query opcodes, timing
  ai_backend.h              the inference seam (exactly one implementation is linked)
  backend_null.cpp          the "no engine" backend (compiled only without ONNX Runtime)
  backend_ort.cpp           ONNX Runtime CPU backend: loader, session LRU, RGBA<->tensor
  ai_ops.h/.cpp             config validation and one tile: pad -> run -> crop
  model_registry.h/.cpp     models.conf parsing, sha256 verification and the IVP_OP_QUERY_MODELS blob
  sha256.h/.cpp             FIPS 180-4 SHA-256 (file and memory), no platform crypto dependency
  perf_registry.h/.cpp      IVP_OP_QUERY_PERF aggregates
  plugin_paths.h/.cpp       where models.conf and the runtime library live
tests/ai_core_test.cpp      headless tests: manifest, tiling, perf, sha256, real inference
tools/fetch_onnxruntime.ps1 fetch the pinned runtime binaries (runtime-v2, NuGet fallback) for any of the four platforms
tools/fetch_models.ps1      download/copy the weights in models.conf and verify their sha256
tools/make_test_model.py    generate the tiny ONNX fixtures used by the tests
tools/ai_compare.cpp        real-photo diagnostics: PSNR/SSIM/MS-SSIM/GMSD, tiled-vs-whole, halo scan, all models, metric self-test
tools/check_tile_cross.py   run one tile through a separate onnxruntime and diff it against the plugin
tools/dml_probe.cpp         bare ORT session, outside the plugin: does this runtime open this model on this provider
tools/ai_smoke.cpp          end-to-end check of the built library through the plugin ABI
cmake/package.cmake         release bundle
cmake/plugins.conf.example  how ImageViewer's manifest refers to this plugin
cmake/models.conf.example   the model manifest format
doc/imageai-plan.md         P0/P1/P2 plan, the SDK contract rationale and P0 status
```

## Build

```bash
git submodule update --init --recursive

# ONNX Runtime binaries: assets of the runtime-v2 release (all four platforms), verified
# against third_party/runtime.conf (headers and licences are already in the checkout)
pwsh tools/fetch_onnxruntime.ps1            # win-x64 cpu, 1.20.1
pwsh tools/fetch_onnxruntime.ps1 -Platform linux-x64
pwsh tools/fetch_onnxruntime.ps1 -Platform win-arm64
pwsh tools/fetch_onnxruntime.ps1 -Provider dml   # third_party/onnxruntime-dml + DirectML.dll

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
`ivPluginGetApiV1`, checks the ABI and the manifest, then drives the model the
manifest reports as installed. Sizes come from that model rather than from the
tool: the image is `max(32x24, min_*)`, the target buffer is that times the
model's `scale`, and the halo is left to the plugin (`overlap = 0`). A model that
accepts the small smoke image - the dynamic fixtures - also gets the tiling
assertion: a two-tile pass with a real halo must equal one untiled pass, byte for
byte. A fixed-input weight takes a single pass at its declared minimum instead,
and says so: laying a tile chain around an input the graph insists on is not
something the harness can do, and `imageai_core_test` already covers the halo the
plugin derives for such a shape.

```bash
imageai_smoke build-win-x64/Release/imageai_plugin.dll --models tests/models
imageai_smoke build-win-x64/Release/imageai_plugin.dll --models model           # Real-ESRGAN x4plus
imageai_smoke build-win-x64/Release/imageai_plugin.dll --models tests/models --model fixed-up2x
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
what is installed; see `cmake/models.conf.example`. The plugin binary carries no
weights: they are files, they stay user-replaceable, and a model you delete from
the manifest stops being offered.

Downloaded weights live in the repo-root `model/` directory, a sibling of `src/`
(`model/models.conf` + the `.onnx` files it names). The generated fixtures
`ctest` needs stay separate in `tests/models`: one is an external asset tens of
megabytes large and dropped in by hand, the other is rebuilt in milliseconds, and
mixing them makes the downloader's destination and the test search path collide.

`model/` is git-ignored by allowlist - `/model/*` plus exceptions for
`models.conf` and `LICENSE-real-esrgan.txt`. **No weight is vendored**: each one is
a release asset named by the manifest's `url` (with `url_mirror` as the fallback)
and pulled by `tools/fetch_models.ps1`, because a committed weight is a blob that
stays in history and every clone pays for it - the 63.9 MiB reference weight cost
80 MiB of history until it was moved out (doc §24.7).

Only commercially usable licenses may be bundled: no `CC BY-NC`, no
research-only weights. Such models can still be dropped in by hand — the
manifest simply records their license. Redistributing one obliges us to ship its
license text, which is why `LICENSE-real-esrgan.txt` stays tracked even though
the weight beside it no longer is.

Source priority when hunting for a weight is fixed: **ModelScope first, then
HuggingFace, then GitHub release assets.** ModelScope is reachable from networks
where `huggingface.co` is not, and both differ from GitHub in what they publish -
HF repos often carry only `pytorch_model.pt` and no ONNX, while GitHub release
assets are exactly the binary that was tested but are the most likely to be
rate-limited or gated. Whatever the source, the manifest records the file's
`sha256`, so provenance is checked rather than trusted.

`pwsh tools/fetch_models.ps1` reads the `url` and `sha256` of each entry and
either downloads or copies the weights into `model/` (or `-ModelsDir`), so
a checkout can be brought to a runnable state with one command. Verification also
happens at load time, which is the one that matters: a weight swapped in by hand
or truncated mid-download produces plausible-looking pixels, and the hash is the
only thing that tells them apart.

## Diagnostics on a real photograph

`imageai_compare` runs the same `ImageAI::RunTile` the plugin calls, on a PPM, and
prints the numbers worth keeping:

```bash
ffmpeg -i photo.jpg -pix_fmt rgb24 photo.ppm
imageai_compare --in photo.ppm --out compare --op denoise --noise 12 --seed 7
imageai_compare --in photo.ppm --scan-halo --op denoise --tile 256
imageai_compare --in photo.ppm --all-models --backend dml
imageai_compare --in photo.ppm --op denoise --model scunet-psnr --inset 32
imageai_compare --self-test
```

`--scan-halo` walks the halo from zero and reports the first width whose tiled
pass matches the untiled one byte for byte — that is the number the manifest's
`overlap` should carry. `--all-models` does the same for every installed model
and every op it declares, as one table: one command to confirm no model leaves a
seam. Neither is registered in `ctest`: they need a photograph and a judgement
call, not an assertion.

Two flags exist because a 1:1 denoising weight cannot be byte exact, so "differs"
alone says nothing:

- `--max-step N` prints the worst and mean per-byte difference in 8-bit steps and
  turns "worst <= N" into a pass (exit 0, `seam: within tolerance`). With
  `--scan-halo` it also gives quantised models a meaningful "first good enough
  halo".
- `--inset N` compares only the interior, dropping an N-pixel band along each
  border. That band is the tiler's own replicated padding, so `--inset` equal to
  the halo is what makes the number a seam instead of a padding difference - a
  single tile covering the whole image reports padding as if it were a seam
  (`scunet-psnr` at 128x128: worst 19 step with one tile, worst 12 at 512x512 with
  sixteen).

A run also prints `peak`: this process's working-set high-water mark with its
scope in words. `--no-whole` is what makes it the tile cost - the number the
manifest's `vram_mb` is calibrated from - and with a manifest that declares one,
the line adds the headroom (`the manifest declares vram_mb 1024 MB, 2.4x that`).
With the whole-image pass in the same run the line says so instead, because a
whole-image peak is not a per-tile estimate.

A super-resolution run also prints quality, because tiling correctness says
nothing about whether the upscale is any good:

```text
quality  : vs truth       PSNR     SSIM  MS-SSIM     GMSD
           nearest       30.03   0.8244   0.9651   0.3133
           bicubic       31.71   0.8654   0.9704   0.2018
           real-esrgan-x4plus    28.10   0.7928   0.9349   0.2087  (closed loop)
delta    : -3.60 dB PSNR, -0.0726 SSIM, -0.0356 MS-SSIM, +0.0068 GMSD vs bicubic
legend   : PSNR, SSIM and MS-SSIM higher is better; GMSD lower is better; MS-SSIM used 5 scale(s)
```

Both baselines are computed from the same input the model saw, so the three rows
answer one question. Without `--gt` the loop closes itself - the source is
box-downscaled by the model's factor and the original becomes the truth - which
is the only option without a dataset. SSIM is printed next to PSNR because MSE
rewards blur, and a perceptual weight can legitimately lose on PSNR while looking
better; the contact sheet is the third opinion.

PSNR and SSIM both average over local intensity error, which is why they cannot
separate "restored the edges" from "smoothed them". MS-SSIM compares
contrast-structure across five scales (the coarsest one carries the luminance
term) and GMSD compares Sobel gradient fields and reports how much that agreement
varies - lower is better, the only column where that is true. On the table above
Real-ESRGAN loses all four to bicubic in a box-downscale closed loop, and that is
the expected answer rather than a disappointment: an area average is the
degradation bicubic inverts almost optimally, while Real-ESRGAN is trained for
camera blur and compression. What the two extra columns buy is the ability to say
so out loud instead of guessing from one number, and `--gt` is the way to measure
the case the loop cannot model.

Measuring that case needs a real degradation pair. The one kept in the plan is a
960x960 crop of `ImageViewer/resource/testImage/test_lake.png`, shrunk to 240x240
three ways - area, area plus light noise and JPEG, and blur plus area plus heavier
noise and JPEG - then upscaled back by the 4x weight:

```bash
ffmpeg -i test_lake.png -vf crop=960:960:480:60 -pix_fmt rgb24 hr.ppm
ffmpeg -i hr.ppm -vf scale=240:240:flags=area lr-area.ppm
ffmpeg -i hr.ppm -vf scale=240:240:flags=lanczos,noise=alls=8:allf=t+u -q:v 5 lr-light.jpg
ffmpeg -i hr.ppm -vf gblur=sigma=1.2,scale=240:240:flags=area,noise=alls=12:allf=t+u -q:v 3 lr-hard.jpg
imageai_compare --in lr-area.ppm --gt hr.ppm --op superres --model real-esrgan-x4plus --backend cpu
```

Three levels are enough to see the shape of the answer: bicubic falls with the
degradation (22.88 -> 22.47 -> 21.96 dB) while the weight barely moves
(20.25 -> 20.29 -> 20.24), so the gap narrows from 2.63 to 1.72 dB and only the
gradient column turns over on the heaviest level. doc/imageai-plan.md section 21
has the full tables and the statistics behind them.

MS-SSIM needs five scales; an image below 32 px reports `n/a` rather than a
number nobody should quote, and small images print how many scales were actually
used. `--self-test` checks all four metrics without a photograph or a model:
identity scores full marks, a graded blur degrades every one monotonically, a
nearest-upscaled source survives the closed loop untouched, and an undersized
image reports `n/a`.

A factor does not always divide the source: 240x135 shrunk by 4 is 60x33 and comes
back as 240x132, three rows short of the truth. Rather than refuse to measure, the
run takes the overlapping top-left region for all three rows and prints which one
it used - `compare : 240x132 of 240x135, factor 4 does not divide the source`. The
number is real, its coverage is stated, and no one has to reconstruct which pixels
it came from.

A fixed-shape export (Real-ESRGAN ships as 1x3x224x224 and nothing else) has no
whole-image reference, so `ai_compare` says so and reports the tiled result
instead, and `--scan-halo` explains why it cannot scan rather than inventing a
number. Every tile is assembled into a `tile + 2*halo` canvas with replicated
edges, which is what the plugin's own padding does and what keeps such a weight
usable.

That canvas is why a frozen export needs no hand-tuned halo: the plugin reads the
input size out of the session and derives the padding, so `--tile` alone is enough
and the manifest's `overlap` becomes a hint for dynamic models only.

```text
plan     : op superres, tile 200, halo 12, backend auto, clean input
fixed    : model input is 224x224 baked in; padded canvas 224x224, halo 12 derived from it
```

`--tile 216` gives halo 4, `--tile 224` gives 0, and a tile larger than 224 is
refused with `tile 300x300 is larger than it; use a tile of at most 224x224`
before anything is allocated. A halo you name yourself is never overruled: if it
misses the frozen size, the run fails and says which two numbers disagree.

`tools/check_tile_cross.py` is the independent opinion on the plugin itself: it
runs one tile through a separate onnxruntime install and compares. A normalisation
or channel-order mistake still produces a picture that looks like a model output;
cross-checking turns it into a number (`max |delta| 1`, `PSNR 94.34 dB` on the
Real-ESRGAN tile above).

When a provider refuses a model, `tools/dml_probe.cpp` is the first thing to run:
it builds a session with default options and no plugin code in the way, so
`session failed` there means the runtime or the hardware, not this repository.
On the development machine (2 GB GTX 960M) it reports
`DmlGraphFusionHelper.cpp(588) ... 80004005` for Real-ESRGAN while the tiny
fixtures open fine — DirectML fuses the whole graph at session creation, and this
one does not fit. Upgrading the runtime to 1.24.x was measured and does not change
that (doc/imageai-plan.md §17), so the manifest declares `backends = cpu` and
`IVP_AI_BACKEND_AUTO` quietly falls back with a reason.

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

When the configured `IMAGEAI_ORT_DIR` carries `DirectML.dll`, the bundle is named
`...-<version>-dml.zip` and ships that DLL too: the plugin binary is identical, but
the runtime it loads is not, and only one of the two runs on a machine without a
usable GPU. `SHA256SUMS.txt` inside the bundle lists every file it carries.

## License

GPL-3.0, see `COPYING`. Model weights carry their own licenses; see
`doc/imageai-plan.md` section 6.
