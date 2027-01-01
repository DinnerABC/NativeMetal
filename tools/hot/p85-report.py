import collections,json,sys
old,new,mode=sys.argv[1:]
def read(path):
    data=json.load(open(path))
    result={}
    for group in ('probe','bench','compare','visual'):
        for item in data.get(group+'Results',[]):
            key=group,str(item['id'])
            if key in result: raise ValueError(key)
            result[key]=('PASS' if item['verified'] else 'FAIL_VISUAL') if group=='visual' else item['status']
    return result
a,b=read(old),read(new)
for g in ('probe','bench','compare','visual'):
    keys={k for k in a.keys() & b.keys() if k[0]==g}
    print(g,len(keys),'matched',*(sum(t[k]=='PASS' for k in keys) for t in (a,b)),'passed')
for key,status in sorted(b.items()):
    if a.get(key)!=status or status!='PASS': print(*key,a.get(key),'->',status)
print(collections.Counter(b.values()))
missing=a.keys()-b.keys()
if mode=='installed':print('Omitted',sorted(missing))
if not b or (mode=='installed' and any('thermal' not in k[1] for k in missing)):sys.exit(2)
if mode!="installed" and not {"m4.ml.mpp_matmul2d","m3.compiler.binary_archive","m3.render.barycentric_pull_model","m3.memory.sparse_texture","m4.compute.persistent_kernel_opts"}.issubset({k[1] for k in b}):sys.exit(2)
if any(v in ('TIMEOUT','CRASH','FAIL_VERIFY') or (a.get(k)=='PASS' and v!='PASS') for k,v in b.items()):sys.exit(1)
