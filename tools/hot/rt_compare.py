"""Compare offscreen 44/47/47p/48 frames. Usage: rt_compare.py mac p9-live."""
from pathlib import Path
import sys

import numpy as np


def read(path):
    if path.suffix == ".rgba32f":
        return np.fromfile(path, "<f4").reshape(64, 96, 4)[:, :, :3]
    # RG11B10Float has the same exponent bias as binary16.
    p = np.fromfile(path, "<u4").reshape(64, 96)
    return np.stack([(((p >> start) & ((1 << n) - 1)) << (15 - n))
                     .astype("<u2").view("<f2").astype(np.float32)
                     for start, n in [(0, 11), (11, 11), (22, 10)]], axis=-1)


for name in ("44.rg11b10", "47.rgba32f", "47p.rgba32f", "48.rgba32f"):
    ref, candidate = (Path(arg) / name for arg in sys.argv[1:])
    if not candidate.exists():
        print(name, "no frame")
        continue
    a, b = read(ref), read(candidate)
    if not np.isfinite(b).all():
        print(name, "nonfinite")
        continue
    err = np.max(np.abs(a - b), axis=-1)
    print(name, "lit", (a != 0).any(axis=-1).sum(), (b != 0).any(axis=-1).sum(),
          "RGB mean/max/p99", err.mean(), err.max(), np.percentile(err, 99),
          "pixels>0.01", (err > .01).sum())
