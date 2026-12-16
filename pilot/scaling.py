"""One-start exploratory stress test on larger synthetic inputs."""
from pilot import select,np,csv,solver
if __name__=='__main__':
    with open('scale.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['data','N','d','k','first','rep','cache','method','calls','seconds','ordered_ids'])
        for n in [20000]:
            d=512
            rng=np.random.default_rng(38)
            centers=rng.normal(size=(75,d))
            X=centers[rng.integers(0,len(centers),n)]+.25*rng.normal(size=(n,d))
            X/=np.linalg.norm(X,axis=1,keepdims=True)
            ref=None
            for method in ['block','screen','lazy']:
                sel,c,t=select(X,100,0,method)
                if ref is None:ref=sel
                assert sel==ref
                w.writerow(['clusters',n,d,100,0,0,1,method,c,t,' '.join(map(str,sel))])
                f.flush()
                print('clusters',n,method,c,t,flush=True)
