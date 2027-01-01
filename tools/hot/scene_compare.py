"""Compare the ten 1080p BGRA8 frames from scene22.py with a second run."""
import sys
from pathlib import Path
import numpy as np

for mode in (1,2):
    for i in range(5):
        tag=f"scene-{mode}-{i}.bgra"
        a,b=[np.fromfile(Path(root)/tag,np.uint8).reshape(1080,1920,4)[:,:,:3] for root in sys.argv[1:]]
        d=np.abs(a.astype(np.int16)-b)
        print(tag, "RGB means",round(a.mean(),3),round(b.mean(),3),"MAE",round(d.mean(),4),"p99",np.percentile(d,99),"max",d.max(),"pixels>8",(d.max(2)>8).sum())
