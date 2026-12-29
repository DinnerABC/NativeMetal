"""Compare fx.mm raw BGRA8 captures in mac/ and sheng/."""
import sys
from pathlib import Path
import numpy as np

names = ["spatial-0", "spatial4-0"] + [
    f"{mode}-{i}" for mode in ("temporal", "motion") for i in range(4)]
for name in names:
    path = Path(name + ".bgra")
    a, b = [np.fromfile(root / path.name, np.uint8).reshape(720, 1280, 4)
            for root in (Path("mac"), Path(sys.argv[1] if len(sys.argv) > 1 else "sheng"))]
    if any(np.ptp(frame[:, :, 0]) < 100 for frame in (a, b)):
        raise ValueError(f"Missing checkerboard contrast in {name}")
    delta = np.abs(a.astype(np.int16) - b)
    err = delta[:, :, :3].max(axis=2)
    print(path.name, "RGB mean/max/p99", round(float(err.mean()), 4),
          err.max(), np.percentile(err, 99), "pixels>8", (err > 8).sum(),
          "alpha mismatch", (delta[:, :, 3] != 0).sum())
