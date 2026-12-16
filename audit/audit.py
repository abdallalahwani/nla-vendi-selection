"""Additional Vendi experiments. See instructions in README.md."""
import pilot as p
from pilot import np, time, csv, Path, GUARD
import hashlib, sys
from math import ceil,log

def load_food(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='9f31b1da8eb0416eeb93f3d037b59e0527bee6bfb5c8307eb4f1641572cc6454'
    X=np.fromfile(path,dtype='<f4').reshape(-1,1536)
    X=X[np.sort(np.unique(X,axis=0,return_index=True)[1])].astype(float)
    assert len(X)==767
    return np.ascontiguousarray(X/np.linalg.norm(X,axis=1)[:,None])

def value(X,I):
    Y=X[I]
    return np.exp(np.log(len(I))-p.trace_h(np.linalg.eigvalsh(Y@Y.T))/len(I))

def quick(X,k,seed,mode):
    t=time.perf_counter()
    n=len(X)
    rng=np.random.default_rng(37267+seed)
    if mode=='random':
        choice=[seed]+rng.choice(np.delete(np.arange(n),seed),k-1,replace=False).tolist()
    else:
        penalty=np.zeros(n)
        choice=[seed]
        for j in range(1,k):
            penalty+=(X@X[choice[-1]])**2
            penalty[choice[-1]]=np.inf
            choice.append(int(np.argmin(penalty)))
    return choice,0,time.perf_counter()-t

def select(X,k,seed,mode):
    """Incremental QR, shared reduced SVD, rank-one LAPACK solver.
    The ordered block algorithm refreshes stale scores until the lazy stop rule holds.
    """
    if mode in ['random','order2']:
        return quick(X,k,seed,mode)
    start=time.perf_counter()
    n,d=X.shape
    selected,stale,nsolved=[seed],np.zeros(n),0
    available=np.ones(n,dtype=bool)
    maxrank=min(d,k)
    Q=np.empty((maxrank,d))
    C=np.empty((n,maxrank))
    rank=0
    rng=np.random.default_rng(5023+seed)
    for step in range(1,k):
        last=selected[-1]
        available[last]=False
        ids=np.flatnonzero(available)
        if mode=='stochastic':
            sz=min(len(ids),ceil(n/k*log(10)))
            if sz<len(ids):
                ids=rng.choice(ids,sz,replace=False)
        if rank<maxrank:
            v=X[last].copy()
            for _ in range(2):
                v-=(Q[:rank]@v)@Q[:rank]
            nv=np.linalg.norm(v)
            if nv>1e-12:
                Q[rank]=v/nv
                C[:,rank]=X@Q[rank]
                rank+=1
        features=C[:,:rank]
        _,s,vt=np.linalg.svd(features[selected],full_matrices=False)
        keep=s>1e-7
        lam=(s[keep][::-1]**2).copy()
        vecs=np.ascontiguousarray(vt[keep][::-1].T)
        best,winner=np.inf,-1
        lazy=mode in ['block','stochastic']
        if lazy:
            ids=ids[np.argsort(stale[ids])]
            block=128
        else:
            block=len(ids)
        for j in range(0,len(ids),block):
            J=ids[j:j+block]
            if lazy and stale[J[0]]>best+GUARD:
                break
            w=np.ascontiguousarray((features[J]@vecs)**2)
            vals=stale[J]
            lo=vals.copy()
            if mode=='linear':
                with np.errstate(invalid='ignore'):
                    theta=np.where(abs(lam-1)<1e-8,1+.5*(lam-1),lam*np.log(lam)/(lam-1))
                lo=np.maximum(lo,w@theta)
            if mode=='screen':
                lo=np.maximum(lo,p.lower(w,lam,16))
            order=np.arange(len(J),dtype=np.int32) if lazy else np.argsort(lo).astype(np.int32)
            count,local,best=p.score_block(lam,w,lo,order,vals,best)
            stale[J]=vals
            nsolved+=count
            if local>=0:
                winner=J[local]
            if count<len(J):
                break
        assert winner>=0
        selected.append(int(winner))
    return selected,nsolved,time.perf_counter()-start

def run(csvpath,inputs,modes,rep=3):
    assert p.solver is not None
    with open(csvpath,'w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['data','N','d','k','first','rep','method','calls','seconds','vendi','ids'])
        for name,X,k,starts in inputs:
            for m in modes: select(X,6,0,m)
            med={m:[] for m in modes}
            for i,seed in enumerate(starts):
                for j in range(rep):
                    offset=(i+j)%len(modes)
                    data={}
                    for m in modes[offset:]+modes[:offset]:
                        I,c,t=select(X,k,seed,m)
                        data[m]=(I,c,t)
                    for m,(I,c,t) in data.items():
                        if m in ['screen','linear','lazy']:
                            assert I==data['block'][0], (m, name, seed)
                        v=value(X,I)
                        med[m].append([c,t,v])
                        out.writerow([name,*X.shape,k,seed,j,m,c,t,v,' '.join(map(str,I))])
                    f.flush()
            print(name,k,{m:np.round(np.median(vals,axis=0),6).tolist() for m,vals in med.items()},flush=True)
if __name__=='__main__':
    X=load_food(sys.argv[1])
    cases=[('reviews',X,k,[0,37,87,211,423]) for k in (20,50,100)]
    cases+=[('digits',p.samples('digits'),50,[0,202,410,709,930])]
    run('extra.csv',cases,['block','screen','linear','stochastic','order2','random'])
