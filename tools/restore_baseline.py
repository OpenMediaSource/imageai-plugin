r"""Reproduces the restore baseline recorded in doc/imageai-plan.md §26.2 and §28.

`imageai_compare` answers "does the pipeline hold together", not "is this weight
any good": it reports super-resolution metrics against bicubic, and a deblur
weight has nothing to compare to there. The numbers that decided `nafnet-gopro`
came from a throwaway probe, which meant the claim "1.50 dB on a sigma-3 blur,
and it runs away on noise" had no way to be re-checked. This script is that probe
with the recorded values attached, so a weight swap, an ONNX Runtime upgrade or a
different machine either reproduces the table or says how far it drifted.

    python tools/restore_baseline.py
    python tools/restore_baseline.py --weight model/nafnet-gopro.onnx \
        --in tests/fixtures/photo320.ppm --tolerance 0.25

It needs the 262 MiB weight, so it is not part of CI; the test entry is registered
only when the weight and the fixture are both on disk (CMakeLists).

Why a real photo and not the `ref*.ppm` fixtures: the tiling fixtures are
high-frequency synthetic grids, which to any restoration network are noise. Read
against those, every candidate looked broken (§26.1), which is how the first round
of this measurement went wrong.

The fixture is a 320x320 crop of ImageViewer's own test image
(`resource/testImage/test_bridge.png`, converted to PPM with ffmpeg, cropped from
(800,380) out of 1920x1080). Same pixels §26.2 was measured on, so the recorded
row values are reproducible rather than merely plausible.
"""

import argparse
import sys

# Imported at module scope because the helpers below are written against numpy,
# but a missing wheel must not surface as a traceback: this machine carries two
# interpreters and only one of them has numpy and onnxruntime. main() names the
# interpreter that failed instead.
try:
    import numpy as np
    import onnxruntime as ort
    IMPORT_ERROR = None
except ImportError as error:  # noqa: BLE001 - re-reported in main()
    np = None
    ort = None
    IMPORT_ERROR = error

# The degenerate cases are the point of the table, not padding: `blur s=3` is the
# only column where this weight beats the input, and the two noise columns are the
# documented reason a noisy photo must go through denoise first (§26.2).
BASELINE = {
    "clean": 45.90,
    "blur s=2": 30.60,
    "blur s=3": 30.67,
    "noise s=5": 5.78,
    "noise s=10": 5.75,
    "blur s=3 + noise s=5": 5.21,
}

# The same seed and the same order as the original probe: the noise draws are
# consumed in dict order, so re-ordering the cases would change the input and the
# comparison would drift for a reason that has nothing to do with the weight.
SEED = 7


def read_ppm(path):
    with open(path, "rb") as handle:
        assert handle.readline().strip() == b"P6", "only binary P6 PPM is read"
        line = handle.readline()
        while line.startswith(b"#"):
            line = handle.readline()
        width, height = (int(value) for value in line.split())
        assert int(handle.readline()) == 255, "only 8-bit PPM is read"
        data = np.frombuffer(handle.read(width * height * 3), dtype=np.uint8)
    return data.reshape(height, width, 3)


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse <= 0 else 10.0 * np.log10(255.0 * 255.0 / mse)


def gaussian_blur(picture, sigma):
    radius = max(1, int(round(3 * sigma)))
    taps = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(taps ** 2) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    out = picture.astype(np.float32)
    for axis in (0, 1):
        pads = [(radius, radius) if index == axis else (0, 0)
                for index in range(out.ndim)]
        padded = np.pad(out, pads, mode="edge")
        acc = np.zeros_like(out)
        for offset, weight in enumerate(kernel):
            acc += weight * np.take(
                padded, np.arange(offset, offset + out.shape[axis]), axis=axis)
        out = acc
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="image",
                        default="tests/fixtures/photo320.ppm",
                        help="8-bit binary PPM the table is measured on")
    parser.add_argument("--weight", default="model/nafnet-gopro.onnx",
                        help="ONNX weight for the restore opcode")
    parser.add_argument("--tolerance", type=float, default=0.20,
                        help="allowed PSNR drift in dB before the run is a failure")
    parser.add_argument("--no-check", action="store_true",
                        help="print the table without comparing it to the record")
    args = parser.parse_args()

    # CMake already checks this before registering the ctest entry, but a manual
    # run can still land on the other Python on the machine.
    if IMPORT_ERROR is not None:
        print(f"baseline: skipped ({sys.executable} cannot import "
              f"numpy/onnxruntime: {IMPORT_ERROR})")
        return 3

    image = read_ppm(args.image)
    session = ort.InferenceSession(args.weight, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def infer(picture):
        planar = np.transpose(picture.astype(np.float32) / 255.0, (2, 0, 1))
        out = session.run(None, {input_name: planar[None].astype(np.float32)})[0][0]
        out = np.clip(out, 0.0, 1.0)
        return np.clip(np.transpose(out, (1, 2, 0)) * 255.0 + 0.5, 0,
                       255).astype(np.uint8)

    rng = np.random.default_rng(SEED)
    cases = {
        "clean": image,
        "blur s=2": gaussian_blur(image, 2.0),
        "blur s=3": gaussian_blur(image, 3.0),
        "noise s=5": np.clip(image + rng.normal(0, 5, image.shape), 0, 255)
            .astype(np.uint8),
        "noise s=10": np.clip(image + rng.normal(0, 10, image.shape), 0, 255)
            .astype(np.uint8),
        "blur s=3 + noise s=5": np.clip(
            gaussian_blur(image, 3.0) + rng.normal(0, 5, image.shape), 0, 255)
            .astype(np.uint8),
    }

    print(f"image  : {args.image} {image.shape[1]}x{image.shape[0]}")
    print(f"weight : {args.weight}")
    print("%-22s %10s %10s %8s %10s %6s" %
          ("case", "in psnr", "out psnr", "delta", "recorded", "verdict"))

    drift = []
    for name, picture in cases.items():
        restored = infer(picture)
        before = psnr(picture, image)
        after = psnr(restored, image)
        recorded = BASELINE.get(name)
        if args.no_check or recorded is None:
            verdict = "-"
        else:
            difference = abs(after - recorded)
            verdict = "ok" if difference <= args.tolerance else f"{difference:+.2f}"
            if verdict != "ok":
                drift.append(name)
        print("%-22s %10.2f %10.2f %+8.2f %10s %6s" %
              (name, before, after, after - before, recorded, verdict))

    if args.no_check:
        return 0
    if drift:
        print(f"baseline: drift beyond {args.tolerance:.2f} dB in "
              f"{len(drift)} case(s): {', '.join(drift)}")
        return 1
    print(f"baseline: ok (all {len(cases)} cases within {args.tolerance:.2f} dB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
