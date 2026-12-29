"""Check Apple MLP values and the independent CPU matrix check from one paired run."""
import argparse
import math
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("inference", type=Path)
parser.add_argument("training", type=Path)
parser.add_argument("--multitile", action="store_true")
args = parser.parse_args()
lines = args.log.read_text().splitlines()
size = 16384 if args.multitile else 4096
if lines.count(f"coop bad=0/{size}") != 1:
    raise SystemExit("missing or failed cooperative matrix reference")
indices = []
for tag in ("BEGIN_infer", "BEGIN_train", "END"):
    if lines.count(tag) != 1:
        raise SystemExit(f"missing or duplicate {tag}")
    indices.append(lines.index(tag))
for index, (path, length) in enumerate(((args.inference, 96), (args.training, 680))):
    ref = list(map(float, path.read_text().splitlines()))
    got = list(map(float, lines[indices[index]+1:indices[index+1]]))
    if len(ref) != length or len(got) != length or not any(ref):
        raise SystemExit(f"invalid comparison for {path}")
    for i, (a, b) in enumerate(zip(ref, got)):
        if not math.isfinite(a) or a != b:
            raise SystemExit(f"{path} mismatch at {i}, reference {a}, device {b}")
    print(f"{path} exact match for {length} printed values")
print(f"passed {size} cooperative outputs")
