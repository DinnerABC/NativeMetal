#!/usr/bin/env python3
"""Compare tightly packed, little-endian RGBA frames. No color conversion."""
import argparse
import json
import math
import struct
from pathlib import Path

FORMATS = {"rgba16f": "<4e", "rgba8": "4B", "bgra8": "4B"}


def pixels(path, fmt, size):
    data = path.read_bytes()
    layout = FORMATS[fmt]
    if len(data) != size * struct.calcsize(layout):
        raise ValueError(f"{path} has {len(data)} bytes, expected {size * struct.calcsize(layout)}")
    for p in struct.iter_unpack(layout, data):
        if fmt == "rgba16f":
            yield p
        else:
            if fmt == "bgra8":
                p = p[2], p[1], p[0], p[3]
            yield tuple(x / 255 for x in p)


def compare(ref, test, width, height, reference_format, test_format, peak, out):
    if min(width, height) <= 0 or not math.isfinite(peak) or peak <= 0:
        raise ValueError("invalid dimensions or peak")
    size = width * height
    result = dict(width=width, height=height, peak=peak, reference=str(ref), test=str(test),
                  reference_format=reference_format, test_format=test_format,
                  reference_nan=0, reference_inf=0, test_nan=0, test_inf=0)
    heat = bytearray(f"P6\n{width} {height}\n255\n".encode())
    errors = []
    for a, b in zip(pixels(ref, reference_format, size), pixels(test, test_format, size), strict=True):
        delta = []
        for x, y in zip(a, b):
            if math.isfinite(x) and math.isfinite(y):
                delta.append(abs(x - y))
            else:
                for side, v in (("reference", x), ("test", y)):
                    if not math.isfinite(v):
                        result[side + ("_nan" if math.isnan(v) else "_inf")] += 1
        errors.extend(delta)
        if len(delta) < 4:
            heat.extend((255, 0, 255))
        else:
            t = round(510 * min(1., max(delta) / peak) ** .5)
            heat.extend((min(255, t), max(0, t - 255), 0))
    errors.sort()
    n = len(errors)
    mse = math.fsum(e * e for e in errors) / n if n else None
    result.update(finite_channels=n, all_finite=n == size * 4,
                  MAE=math.fsum(errors) / n if n else None,
                  MaxDiff=errors[-1] if n else None,
                  P99=errors[math.ceil(.99 * n) - 1] if n else None,
                  PSNR=(20 * math.log10(peak) - 10 * math.log10(mse) if mse
                        else "Infinity" if n else None))
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".ppm").write_bytes(heat)
    Path(str(out) + ".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("--width", required=True, type=int)
    p.add_argument("--height", required=True, type=int)
    p.add_argument("--format", choices=FORMATS, default="rgba16f")
    p.add_argument("--test-format", choices=FORMATS)
    p.add_argument("--peak", type=float, default=1., help="PSNR and heatmap peak")
    p.add_argument("--out", type=Path, required=True, help="output prefix")
    a = p.parse_args()
    result = compare(a.reference, a.test, a.width, a.height, a.format,
                     a.test_format or a.format, a.peak, a.out)
    print(json.dumps(result))
    return 0 if result["all_finite"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
