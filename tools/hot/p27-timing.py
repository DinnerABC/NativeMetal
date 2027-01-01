"""Instrument a private build of the pinned paired harness. Write only after each sweep."""
from pathlib import Path
import sys
bench,out=map(Path,sys.argv[1:])
(out/'nm_gpubench.mm').write_bytes((bench/'nm_gpubench.mm').read_bytes())
s=(bench/'paired.inc').read_text()
def sub(a,b):
    global s
    assert s.count(a)==1, a
    s=s.replace(a,b)
sub('        std::vector<Sample> result;', '''        std::vector<Sample> result;
        struct Phase { double entered, retired, awake; };
        std::vector<Phase> phases(iters+warm);
        auto clockUs=[](){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3;};''')
sub('            __block NSError *error = nil;', '''            auto *phase=&phases[i+warm];
            __block NSError *error = nil;''')
for obj in ('b','fb'):
    sub('                    error = '+obj+'.error;', '''                    phase->entered=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3;
                    phase->retired='''+obj+'''.GPUEndTime*1e6;
                    error = '''+obj+'.error;')
sub('            auto endTime = mach_absolute_time();','''            auto endTime = mach_absolute_time();
            phase->awake=clockUs();''')
sub('        return result;', '''        for (int i=warm;i<warm+iters;++i) {
            auto &phase=phases[i];
            fprintf(stderr,"phase %.4f %.4f\\n",phase.entered-phase.retired,phase.awake-phase.entered);
        }
        return result;''')
(out/'paired.inc').write_text(s)
