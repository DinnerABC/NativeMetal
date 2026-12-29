"""Compare hmx-panels logs to Apple MPS, or compare four offscreen RT frames."""
import argparse
import math
import re
import struct
from pathlib import Path

def compare_panels(ref, target, partial):
    expected = {}
    for line in ref.read_text().splitlines():
        m = re.fullmatch(r'(\d+x\d+x\d+) changed=([01]) hash=([0-9a-f]{8})', line)
        if not m or (m[1],int(m[2])) in expected:
            raise ValueError(line)
        expected[m[1],int(m[2])] = m[3]
    seen = set()
    for line in target.read_text().splitlines():
        m = re.fullmatch(r'(\d+x\d+x\d+) pass=(\d+) hit=(-?\d+) pack=\d+ rpc=\d+ hash=([0-9a-f]{8}) bad=(\d+)', line)
        if not m:
            if re.match(r'\d+x\d+x\d+ |invoke failed|close=[1-9]',line):
                raise ValueError(line)
            continue
        shape, step = m[1], int(m[2])
        if (shape,step) in seen or step>6 or int(m[3])!=(-1,0,1,1,1,0,1)[step]:
            raise ValueError('bad pass or stale cache: '+line)
        if m[4]!=expected.get((shape,int(step>=5))) or int(m[5]):
            raise ValueError('output mismatch: '+line)
        seen.add((shape,step))
    shapes={s for s,_ in seen} if partial else {s for s,_ in expected}
    if not shapes or seen!={(s,i) for s in shapes for i in range(7)}:
        raise ValueError('missing test cases')
    print(f'{len(shapes)} shapes, {len(seen)} passes, all digests and cache transitions match')

def channel(bits, mantissa):
    # Packed unsigned float, five exponent bits with the binary16 bias.
    return struct.unpack('<e', struct.pack('<H', bits << (10-mantissa)))[0]

def colors(path):
    data=path.read_bytes()
    packed=path.suffix=='.rg11b10'
    if len(data)!=96*64*(4 if packed else 16):
        raise ValueError(f'{path}: incompatible frame length')
    if packed:
        for (v,) in struct.iter_unpack('<I',data):
            yield (channel(v&2047,6),channel((v>>11)&2047,6),channel(v>>22,5))
    else:
        yield from struct.iter_unpack('<4f',data)

def compare_frames(ref,target):
    bad=False
    for name in ('44.rg11b10','47.rgba32f','47p.rgba32f','48.rgba32f'):
        errors=[]
        for a,b in zip(colors(ref/name),colors(target/name)):
            delta=[abs(u-v) for u,v in zip(a,b)]
            if not all(map(math.isfinite,delta)):
                raise ValueError('nonfinite pixel: '+name)
            errors.append(max(delta))
        changed=sum(e!=0 for e in errors)
        print(f'{name}: changed={changed}/{len(errors)} max={max(errors):g} mean={sum(errors)/len(errors):g}')
        bad |= bool(changed)
    if bad:
        raise SystemExit(1)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=['panels','frames'])
    ap.add_argument('reference',type=Path)
    ap.add_argument('candidate',type=Path)
    ap.add_argument('--partial',action='store_true',help='allow a subset of shapes, still require all seven passes')
    a=ap.parse_args()
    if a.kind=='panels':compare_panels(a.reference,a.candidate,a.partial)
    else:compare_frames(a.reference,a.candidate)
