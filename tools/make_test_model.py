r"""Generates the tiny ONNX models the acceptance tests run against.

The plugin ships no weights and a real super-resolution or denoising network is
tens to hundreds of megabytes, so the P0 pipeline (RGBA8 tile -> tensor ->
session -> tile) is verified with two fixtures this script authors, both of them
CC0 and a few hundred bytes:

  * `tile-up2x` - a 2x nearest-neighbour Resize. Exact replication, so a tiling
    bug shows up as a wrong pixel rather than as a slightly softer border. It
    needs no context at all, which makes it the cheap "is the plumbing right"
    case.
  * `denoise-gauss3` - a 3x3 Gaussian convolution with edge (replicate) padding,
    i.e. a plain but real 1:1 denoiser. It reads a one-pixel neighbourhood, so it
    is the opposite case: the tiled result only matches the untiled one when the
    caller passes at least one real halo pixel per side.

    python tools/make_test_model.py --out tests/models

Then point the plugin at it:

    set IMAGEAI_MODELS_DIR=tests\models
    ctest --test-dir build-win-x64 -C Release

Both `.onnx` files and the whole `tests/models` directory are git-ignored; only
this generator is versioned. The same two entries are what `tools/ai_compare.cpp`
uses to produce the real-image baseline recorded in `doc/imageai-plan.md`.
"""

import argparse
import os

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np


def build_upscaler(scale: int) -> onnx.ModelProto:
    # Dynamic H/W so one file covers every tile size the host may send.
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, "height", "width"])
    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 3, "out_height", "out_width"])

    # roi is unused by "asymmetric" but Resize still wants a placeholder.
    roi = numpy_helper.from_array(np.zeros((0,), dtype=np.float32), name="roi")
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, float(scale), float(scale)], dtype=np.float32),
        name="scales")

    resize = helper.make_node(
        "Resize",
        inputs=["input", "roi", "scales"],
        outputs=["output"],
        mode="nearest",
        # asymmetric + floor is what makes this an exact pixel replication:
        # with the default half_pixel/round_prefer_floor the first row and column
        # are duplicated and the comparison would no longer be pixel-exact.
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    )

    graph = helper.make_graph([resize], "nearest_up2x", [input_info],
                              [output_info], initializer=[roi, scales])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="imageai-plugin test fixture",
        doc_string="Nearest-neighbour upscaler used by the AI tile tests",
    )
    model.ir_version = 8  # readable by every ONNX Runtime >= 1.12
    return model


def build_denoiser() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, "height", "width"])
    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 3, "height", "width"])

    # Edge, not zero padding: ONNX calls replicate padding "edge", and a zero
    # border darkens the frame so the 1:1 output could never match the untiled
    # pass at the image edge.
    pads = numpy_helper.from_array(
        np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), name="pads")
    pad = helper.make_node("Pad", inputs=["input", "pads"],
                           outputs=["padded"], mode="edge")

    # One 3x3 Gaussian per channel (grouped convolution). The weights sum to 1,
    # so a flat tile comes back unchanged - the strongest available check that
    # RGBA -> NCHW -> RGBA neither shifts nor rescales anything.
    kernel = np.zeros((3, 1, 3, 3), dtype=np.float32)
    gaussian = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    for channel in range(3):
        kernel[channel, 0] = gaussian
    weight = numpy_helper.from_array(kernel, name="kernel")

    conv = helper.make_node("Conv", inputs=["padded", "kernel"],
                            outputs=["output"], group=3)

    graph = helper.make_graph([pad, conv], "gaussian_denoise3", [input_info],
                              [output_info], initializer=[pads, weight])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="imageai-plugin test fixture",
        doc_string="3x3 Gaussian denoiser used by the AI tile tests",
    )
    model.ir_version = 8
    return model


def build_fixed_upscaler(scale: int, size: int) -> onnx.ModelProto:
    """Same nearest 2x graph, but with the input size frozen at `size` x `size`.

    This is the fixture for the case Real-ESRGAN actually ships as: an exporter
    that baked one input resolution into the graph accepts nothing else, so the
    padded canvas has to land exactly on it and the halo follows from the tile.
    A dynamic model cannot express that constraint, which is why a second file is
    needed rather than a second manifest entry.
    """
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, size, size])
    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 3, size * scale, size * scale])

    roi = numpy_helper.from_array(np.zeros((0,), dtype=np.float32), name="roi")
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, float(scale), float(scale)], dtype=np.float32),
        name="scales")

    resize = helper.make_node(
        "Resize",
        inputs=["input", "roi", "scales"],
        outputs=["output"],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    )

    graph = helper.make_graph([resize], "nearest_fixed_up2x", [input_info],
                              [output_info], initializer=[roi, scales])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="imageai-plugin test fixture",
        doc_string="Nearest-neighbour upscaler with a frozen input size",
    )
    model.ir_version = 8
    return model


MANIFEST = """\
; Generated by tools/make_test_model.py -- do not edit.
; `tile-up2x` is a 2x nearest-neighbour model: exact replication, so a tiling
; bug shows up as a wrong pixel rather than as a slightly softer border.
; `denoise-gauss3` is a 3x3 Gaussian 1:1 denoiser: it reads a one-pixel
; neighbourhood, so it is the fixture where a missing halo becomes visible.

[tile-up2x]
name = Nearest upscaler 2x (test fixture)
version = 1.0.0
ops = superres
backends = cpu
scale = 2
tile = 64
overlap = 4
vram_mb = 0
weights = nearest-asym-2x.onnx
license = CC0-1.0

[denoise-gauss3]
name = 3x3 Gaussian denoiser (baseline fixture)
version = 1.0.0
ops = denoise
backends = cpu
scale = 0
tile = 256
overlap = 8
vram_mb = 0
weights = denoise-gauss3.onnx
license = CC0-1.0

[fixed-up2x]
name = Nearest upscaler 2x, fixed 64x64 input (test fixture)
version = 1.0.0
ops = superres
backends = cpu
scale = 2
; 48 + 2*4 = 56, which a 64x64 export refuses. The manifest hint is deliberately
; wrong so the test proves the plugin derives the halo from the model instead:
; 48 + 2*8 = 64. Do not "fix" these two numbers.
tile = 48
overlap = 4
vram_mb = 0
weights = nearest-fixed-64-2x.onnx
license = CC0-1.0

[budget-up2x]
name = Nearest upscaler 2x (budget fixture)
version = 1.0.0
ops = superres
backends = cpu
scale = 2
; The same dynamic graph as `tile-up2x`, but with a declared footprint so a small
; `max_vram_mb` has something to cut: `TestOrtShrink` asks for tile 64, has to be
; refused, and then walks the tile `FittedTile` answers with. The 64 MB figure is
; fiction - a nearest-neighbour graph allocates nothing worth measuring - but the
; budget arithmetic needs a number, and this entry is the one place it may be made
; up. 64 = 72x72 canvas at `overlap = 4`, so 16 MB halves the side exactly.
tile = 64
overlap = 4
vram_mb = 64
weights = nearest-asym-2x.onnx
license = CC0-1.0

[budget-fixed-up2x]
name = Nearest upscaler 2x, fixed 64x64 input (budget fixture)
version = 1.0.0
ops = superres
backends = cpu
scale = 2
; The `no fit` branch needs a model that is both fixed-shape *and* has a declared
; footprint: `fixed-up2x` refuses a smaller canvas but says `vram_mb = 0`, so the
; budget never bites and the row reads `fits`. This entry is that combination, in
; the same deliberately-fictional spirit as `budget-up2x`: 56 + 2*4 = 64 is the
; frozen canvas, so 16 MB is its reference and 4 MB sustains 32x32 - half the side,
; which the export cannot take. Used by `TestBudgetedFixedFixture` and by
; `ai_compare --all-models --vram 4`, where it prints `no fit` with the reason.
tile = 56
overlap = 4
vram_mb = 16
weights = nearest-fixed-64-2x.onnx
license = CC0-1.0
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join("tests", "models"),
                        help="directory for the models and models.conf")
    parser.add_argument("--scale", type=int, default=2,
                        help="upscale factor of the nearest fixture")
    parser.add_argument("--fixed-size", type=int, default=64,
                        help="frozen input edge of the fixed-shape fixture")
    args = parser.parse_args()

    upscaler = build_upscaler(args.scale)
    onnx.checker.check_model(upscaler)
    denoiser = build_denoiser()
    onnx.checker.check_model(denoiser)
    fixed = build_fixed_upscaler(args.scale, args.fixed_size)
    onnx.checker.check_model(fixed)

    os.makedirs(args.out, exist_ok=True)
    for name, model in (("nearest-asym-2x.onnx", upscaler),
                        ("denoise-gauss3.onnx", denoiser),
                        ("nearest-fixed-64-2x.onnx", fixed)):
        path = os.path.join(args.out, name)
        onnx.save(model, path)
        print(f"wrote {path} ({os.path.getsize(path)} bytes)")

    manifest_path = os.path.join(args.out, "models.conf")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(MANIFEST)
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
