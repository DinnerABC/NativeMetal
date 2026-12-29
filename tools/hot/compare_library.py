"""Compare reflected function identities and PSO results from paired catalog logs."""
import collections
import pathlib
import sys

def read(path):
    rows = collections.defaultdict(dict)
    for line in pathlib.Path(path).read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in ('LIB', 'FN', 'PSO', 'RENDER', 'RESULT'):
            rows[fields[0]][' '.join(fields[1:-1])] = fields[-1]
    if not rows['FN'] or not rows['LIB']:
        raise ValueError('missing library or function records')
    return rows

if __name__ == '__main__':
    ref, gpu = map(read, sys.argv[1:])
    failed = False
    for tag in sorted(set(ref) | set(gpu)):
        for key in sorted(set(ref[tag]) | set(gpu[tag])):
            a, b = ref[tag].get(key), gpu[tag].get(key)
            if a != b or (tag in ('RESULT', 'PSO', 'RENDER') and a == '0'):
                print(tag, key, a, b)
                failed = True
    sys.exit(int(failed))
