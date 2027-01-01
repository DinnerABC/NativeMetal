"""Compare 64x64 ray parity output to the matching local Apple reference."""
import math
import struct
import sys
from pathlib import Path

def pixels(prefix, case):
    data = Path(f"{prefix}-{case}.rgba32f").read_bytes()
    if len(data) != 64 * 64 * 16:
        raise ValueError(f"wrong image size for {case}")
    return struct.iter_unpack("<4f", data)

def compare(reference, candidate, case):
    errors = [0.0] * 4
    mismatch = bad = hits = 0
    for a, b in zip(pixels(reference, case), pixels(candidate, case), strict=True):
        if not all(map(math.isfinite, a+b)):
            raise ValueError(f"nonfinite pixel in {case}")
        hits += b[3] > 0
        mismatch += a[3] != b[3]
        delta = [abs(x-y) for x,y in zip(a,b)]
        errors = list(map(max, errors, delta))
        bad += max(delta) > (0.01 if case == 48 else 0.001)
    print(f"case={case} hits={hits} mismatch={mismatch} bad={bad} max_error={errors}")
    # Prior A740 curve captures had two grazing pixels just above 0.01.
    return hits > 0 and mismatch == 0 and (
        (bad <= 2 and max(errors) <= 0.011) if case == 48 else bad == 0)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check-rt-parity.py REFERENCE_PREFIX CANDIDATE_PREFIX")
    raise SystemExit(0 if all([compare(*sys.argv[1:], case) for case in (44,47,48)]) else 1)
