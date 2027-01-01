"""Validate saved results without touching the tablet."""
import json, math, statistics, subprocess, sys
from pathlib import Path
from render_diff import compare

here=Path(__file__).resolve().parent
logs=here.parents[3]/'inputs/logs'
out=Path(sys.argv[1]).resolve()
r=out/'result'
suite=(out/'suite').read_text().strip()
if len(sys.argv)>2 and sys.argv[2] and sys.argv[2]!=suite:
    sys.exit('Requested suite does not match saved run')
# The original full P35 run predates the private cache upgrade probe.
legacy=(out/'head').read_text().strip()=='d4f81529e545f622cc4eb6bf3d524ca87274cb5a'
status=dict(line.split() for line in (r/'status').read_text().splitlines())
issues=[k for k,v in status.items() if v!='0']
groups=dict(graphics='triangle msaa transient layered indexed combined zspill sspill mesh tile tile_sparse',sparse='sparse',link='link reflect',rate='oldrate rate warm',
            ml='gpu auto fused',rt='rt hwrt',regression='time write read queue depth gmem sysmem steady',steady='steady')
if suite not in (*groups, 'all', 'perf', 'focus'):
    sys.exit('Unknown saved suite')
if legacy:
    groups['rate']='rate'
for group,names in groups.items():
    if suite==group or (suite=='focus' and group=='rate') or (suite=='all' and group!='steady'):
        issues.extend(k for k in names.split() if k not in status)
live=(out/'live.log').read_text().splitlines()
if not live or not live[0].startswith('boot=') or live[-1]!='end='+live[0][5:]:
    issues.append('boot verification')
report={'status':status,'issues':issues}
if suite in ('all','rate','focus') and not legacy:
    missing=[name for name in ('old.keys','new.keys','warm.log','rate.log') if not (r/name).is_file()]
    if missing:
        sys.exit('Missing cache evidence: '+', '.join(missing))
    for name in ('rate.log','warm.log'):
        lines=(r/name).read_text().splitlines()
        if not any(line.startswith('fragment dual decoder 4096 pixels ') and
                   line.endswith('callback_order=123') for line in lines):
            issues.append('missing fragment or callback evidence in '+name)
    old=set((r/'old.keys').read_text().splitlines())
    new=set((r/'new.keys').read_text().splitlines())
    warm=(r/'warm.log').read_text().count('NM writable AIR hit ')
    print('AIR prior files, added files, warm hits',len(old),len(new-old),warm)
    if 'NM persistent PSO hit' not in (r/'warm.log').read_text():
        issues.append('missing warm PSO hit')
    if not old or not old<new or warm<6: issues.append('cache migration')
if suite in ('all','perf','focus'):
    lanes=['base','new','classic']
    draws=['draw_'+str(i) for i in [1,64,256,1024]]
    metrics=('encode_ms','submit_ms','wait_ms','feedback_ms','wake_ms','wall_ms','end_to_end_ms')
    times={}
    for i in range(1,7):
        for lane in lanes:
            name=f'{i}-{lane}'
            data=json.loads((r/(name+'.json')).read_text())
            assert status[name]=='0' and data['all_pass'] and data['backend']==('classic' if lane=='classic' else 'metal4')
            assert 'verified image ' in (r/(name+'.log')).read_text()
            assert sorted(x['name'] for x in data['scenarios'])==sorted(draws)
            phases=[list(map(float,line.split()[1:])) for line in (r/(name+'.log')).read_text().splitlines() if line.startswith('phase ')]
            assert len(phases)==1200
            for pos,row in enumerate(data['scenarios']):
                assert row['pass'] and row['n']==300
                sample=row['samples']
                sample['end_to_end_ms']=[a+b for a,b in zip(sample['encode_ms'],sample['wall_ms'])]
                sample['wait_ms']=[a-b for a,b in zip(sample['wall_ms'],sample['submit_ms'])]
                for col,key in enumerate(['feedback_ms','wake_ms']):
                    sample[key]=[pair[col]/1000 for pair in phases[300*pos:300*(pos+1)]]
                for metric in metrics:
                    samples=sample[metric]
                    assert len(samples)==300 and all(math.isfinite(t) and t>=0 for t in samples)
                    times.setdefault((row['name'],metric,lane),[]).append(1000*statistics.median(samples))
    report['performance']={}
    report['slower_vs_base']=[]
    print('microseconds P70 / new / classic, paired change vs P70 / classic')
    for name in draws:
        report['performance'][name]={}
        for metric in metrics:
            series=[times[name,metric,lane] for lane in lanes]
            means=list(map(statistics.median,series))
            changes=[100*statistics.median(n/b-1 for n,b in zip(series[1],ref)) for ref in [series[0],series[2]]]
            wins=sum(n<b for n,b in zip(series[1],series[0]))
            if metric=='end_to_end_ms' and changes[0]>0:
                report['slower_vs_base'].append(name)
            print(name,metric,*[round(t,2) for t in means+changes],f'{wins}/6')
            report['performance'][name][metric]={'rounds_us':dict(zip(lanes,series)),'change_pct':changes,'wins':wins}
if suite in ('all','rt') and status.get('hwrt')=='0':
    if 'A740 static hardware leaves=' not in (r/'hwrt.log').read_text():
        issues.append('missing A740 hardware leaf evidence')
    rc=subprocess.run([sys.executable,here/'check-rt-parity.py',logs/'sheng-panels/p7/mac',r/'hw'])
    if rc.returncode: issues.append('hardware ray parity')
if suite in ('all','rt') and status.get('rt')=='0':
    rc=subprocess.run([sys.executable,here/'check-rt-parity.py',logs/'sheng-panels/p7/mac',r/'sheng'])
    if rc.returncode: issues.append('ray parity')
if suite in ('all','regression','steady') and status.get('steady')=='0':
    apple=logs/'sheng-metal4-q2/run1/abba-20261231-110618-90794/apple'
    frames=sorted((r/'frames').glob('*.rgba16f'))
    assert len(frames)==18
    for f in frames:
        row=compare(apple/f.name,f,192,192,'rgba16f','rgba16f',1.,out/'diff'/f.stem)
        ok=row['all_finite'] and (row['MaxDiff']<=1 if f.stem=='fp16_edge' else row['MaxDiff']<.005)
        if f.stem.startswith('mrt_'): ok=ok and row['MAE']<.001 and float(row['PSNR'])>60
        if not ok: issues.append(f.name)
    samples=json.loads((r/'frames/leak.json').read_text())['samples']
    assert [x['round'] for x in samples]==list(range(0,1001,50))
    late=samples[-8:]
    report['slopes']={k:statistics.linear_regression([s['round'] for s in late],[s[k] for s in late]).slope
                      for k in ['phys_footprint','rss','currentAllocatedSize']}
    print('18 frames, late bytes per round', report['slopes'])
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print('Functional or evidence failures:',issues)
if 'performance' in report: print('Higher paired end-to-end time vs P70:',report['slower_vs_base'])
sys.exit(bool(issues))
