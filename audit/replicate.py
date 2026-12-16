"""Independent Gram-based check and simple analysis of the timing files."""
from audit import np, sys, csv, p, load_food
from collections import defaultdict
def summarize(path):
    groups=defaultdict(list)
    for r in csv.DictReader(open(path)):
        groups[(r["data"],int(r["k"]))].append(r)
    for (name,k),records in groups.items():
        reference={x["first"]:x["ids"] for x in records if x['method']=='block'}
        print(name,k,len(reference),'starts')
        for m in dict.fromkeys(x['method'] for x in records):
            entries=[x for x in records if x["method"]==m]
            ms,score,solves=np.median([[1000*float(x['seconds']),float(x['vendi']),float(x['calls'])] for x in entries],axis=0)
            if m in ['block','screen','linear']:
                assert all(x['ids']==reference[x['first']] for x in entries)
            overlap=np.mean([len(set(x['ids'].split()) & set(reference[x['first']].split())) for x in entries])
            print(f'{m:>12} {ms:9.3f} ms  Vendi {score:8.4f}  calls {solves:7.0f}  mean overlap {overlap:.2f}/{k}')
if __name__=='__main__':
    for file in sys.argv[2:]:
        summarize(file)
    X=load_food(sys.argv[1])
    I,_,_=p.select(X,50,0,'screen')
    print('Independent full Gram audit, review start 0',p.check(X,I))
