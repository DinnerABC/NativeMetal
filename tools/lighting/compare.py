# SPDX-License-Identifier: BSD-2-Clause-Patent
import json, math, struct

CASES = 'varying rim halfRim div16 deriv tangent bones mul32 sampleMap srgb normalMap bc5 ibl iblOffset divNormal divWide edge16 edgeNormal indirect rounding edgeRef bitsNormal bitsDirect shadow'.split()


def compare(folder):
    failed = 0
    report = {}
    for case in CASES:
        def read(dev, mode):
            f = folder/dev/(mode+'-'+case+'.raw')
            if f.exists() and f.stat().st_size == 8192:
                return struct.unpack('<4096e', f.read_bytes())
        ref = read('mac', 'classic')
        rows = report[case] = {}
        for dev, mode in [('mac','metal4'), ('tablet','classic'), ('tablet','metal4'),
                          ('tablet','paired'), ("validation","metal4"), ("validation","classic"), ("optout","metal4"), ("nowiden","metal4"), ("both","metal4")]:
            a = read(dev,'classic') if mode == 'paired' else ref
            b = read(dev,'metal4' if mode == 'paired' else mode)
            key = dev+'-'+mode
            if not a or not b or not any(a):
                rows[key] = 'missing or empty reference'
                failed += 1
                continue
            diff = [abs(x-y) if math.isfinite(x-y) else math.inf for x,y in zip(a,b)]
            peak = max(diff)
            i = diff.index(peak)
            # Diagnostic thresholds, not Metal conformance limits.
            tol = 0 if mode == 'paired' else .003
            count = sum(any(x>tol for x in diff[j:j+4]) for j in range(0,len(diff),4))
            rows[key] = dict(pixels=count, nonfinite=sum(not math.isfinite(x) for x in diff),
                             peak=peak if math.isfinite(peak) else 'inf',
                             worst=[i//4%32,i//128,i%4,str(a[i]),str(b[i])])
            failed += bool(count)
    (folder/'pixels.json').write_text(json.dumps(report,indent=2))
    return failed
