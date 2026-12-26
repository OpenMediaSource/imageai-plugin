"""Cross-check one tile against the plugin's own output.

The plugin cannot be trusted to say "the numbers are right" about itself: a
normalisation or channel-order mistake in the RGBA<->NCHW path produces pixels
that look like a model output. This script runs the same tile through a separate
onnxruntime and compares it with what the plugin wrote, so a mismatch shows up as
a number instead of as "looks a bit grey".

    python tools/check_tile_cross.py --model tests/models/real/realesrgan-x4.onnx \
        --source build-win-x64/compare/superres-input.ppm \
        --plugin build-win-x64/compare/superres-result.ppm \
        --tile 200 --halo 12 --scale 4
"""

import argparse

import numpy as np
import onnxruntime as ort


def read_ppm(path):
    with open(path, "rb") as handle:
        data = handle.read()
    if not data.startswith(b"P6"):
        raise SystemExit(f"{path} is not a binary PPM")
    fields = []
    index = 2
    while len(fields) < 3:
        while data[index:index + 1].isspace():
            index += 1
        if data[index:index + 1] == b"#":
            while data[index:index + 1] not in (b"\n", b""):
                index += 1
            continue
        start = index
        while not data[index:index + 1].isspace():
            index += 1
        fields.append(int(data[start:index]))
    index += 1
    width, height, maxval = fields
    if maxval != 255:
        raise SystemExit(f"{path}: maxval {maxval} is not supported")
    pixels = np.frombuffer(data[index:index + width * height * 3], dtype=np.uint8)
    return pixels.reshape(height, width, 3).copy()


def canvas(source, tx, ty, tile, halo):
    """The tile the plugin assembles: (tile + 2*halo)^2, edges replicated."""
    size = tile + halo * 2
    ys = np.clip(np.arange(size) + ty - halo, 0, source.shape[0] - 1)
    xs = np.clip(np.arange(size) + tx - halo, 0, source.shape[1] - 1)
    return source[np.ix_(ys, xs)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True, help="PPM the plugin was given")
    parser.add_argument("--plugin", required=True, help="PPM the plugin produced")
    parser.add_argument("--tile", type=int, default=200)
    parser.add_argument("--halo", type=int, default=12)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--tx", type=int, default=0)
    parser.add_argument("--ty", type=int, default=0)
    args = parser.parse_args()

    source = read_ppm(args.source)
    produced = read_ppm(args.plugin)

    tile = canvas(source, args.tx, args.ty, args.tile, args.halo)
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    feed = tile.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = session.run(None, {name: feed})[0][0]
    reference = np.clip(out.transpose(1, 2, 0) * 255.0, 0, 255).round().astype(np.uint8)

    # The interior the plugin keeps, in the source's own coordinates.
    height = min(args.tile, source.shape[0] - args.ty)
    width = min(args.tile, source.shape[1] - args.tx)
    mine = reference[args.halo * args.scale:(args.halo + height) * args.scale,
                      args.halo * args.scale:(args.halo + width) * args.scale]
    theirs = produced[args.ty * args.scale:(args.ty + height) * args.scale,
                      args.tx * args.scale:(args.tx + width) * args.scale]

    if mine.shape != theirs.shape:
        raise SystemExit(f"shape mismatch: {mine.shape} vs {theirs.shape}")
    delta = mine.astype(np.int16) - theirs.astype(np.int16)
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    psnr = 99.0 if mse == 0 else 10.0 * np.log10(255.0 * 255.0 / mse)
    print(f"interior   : {width}x{height} source px -> {theirs.shape[1]}x{theirs.shape[0]}")
    print(f"max |delta|: {int(np.abs(delta).max())}")
    print(f"PSNR       : {psnr:.2f} dB")
    print(f"mean  ref  : {mine.reshape(-1, 3).mean(axis=0).round(2)}")
    print(f"mean  plg  : {theirs.reshape(-1, 3).mean(axis=0).round(2)}")
    print("verdict    : " + ("pipeline matches" if psnr > 60.0 else "PIPELINE DIFFERS"))


if __name__ == "__main__":
    main()
