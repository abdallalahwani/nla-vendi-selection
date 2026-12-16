"""Check the stored CSV, independent of the optional review input."""
from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, median

def summarize(filename):
    runs=defaultdict(dict)
    with open(filename, newline='') as f:
        for r in csv.DictReader(f):
            key=(r['data'],int(r['k']),int(r['seed']))
            runs[key][r['method']]=r
    grouped=defaultdict(list)
    steps=unc=changed=0
    all_ratios=[]
    for (name,k,seed),d in runs.items():
        q,b,l=d['quad29'],d['block'],d['logdet1']
        assert q['ordered_ids']==b['ordered_ids']==d['screen']['ordered_ids']
        for row in d.values():
            assert len(set(row['ordered_ids'].split()))==k
        steps+=k-1
        unc+=int(q['fallback_steps'])
        changed+=int(q['corrected'])
        ratio=float(l['vendi'])/float(q['vendi'])
        all_ratios.append(ratio)
        grouped[(name,k)].append(d)
    print('matched runs, steps, fallback steps, changed decisions',len(runs),steps,unc,changed)
    print('min, max within-run single-shift Vendi ratio',min(all_ratios),max(all_ratios))
    print('data k starts, median times (ms) for block, screen, quad29, logdet1, quad/logdet time ratio, single-shift ratio of mean scores (%)')
    for (name,k),items in grouped.items():
        times=[1000*median(float(d[m]['time']) for d in items) for m in ('block','screen','quad29','logdet1')]
        ratio=mean(float(d['logdet1']['vendi']) for d in items)/mean(float(d['quad29']['vendi']) for d in items)
        print(name,k,len(items),*[round(x,3) for x in times],round(times[2]/times[3],2),round(100*ratio,4))

if __name__=='__main__':
    import sys
    summarize(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent/'results'/'measurements.csv')
