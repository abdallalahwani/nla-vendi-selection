"""Numerical tests of joint pivoted Cholesky for greedy order-one Vendi."""
from quad import bounds, p, select, load_food, np, time
from audit import value, csv
import sys

def one(X,k,seed,shift=1.):
    """Greedy logdet on K + shift I, using identical first index."""
    t0=time.perf_counter()
    diag=np.ones(len(X))*(1+shift)
    L=np.empty((k-1,len(X)))
    I=[seed]
    for j in range(k-1):
        i=I[-1]
        L[j]=(X@X[i]-L[:j,i]@L[:j,:])/np.sqrt(diag[i])
        diag-=L[j]**2
        diag[i]=-np.inf
        I.append(int(np.argmax(diag)))
    return I,0,0,time.perf_counter()-t0

def resolve(X,I,amb):
    # absolute trace, same constant for all competitors at this step
    Y=X[I]
    B=np.empty((len(I)+1,len(I)+1))
    B[:-1,:-1]=Y@Y.T
    B[-1,-1]=1
    best=float("inf")
    for i in amb:
        B[-1,:-1]=B[:-1,-1]=Y@X[i]
        score=p.trace_h(np.linalg.eigvalsh(B))
        if score<best:
            winner,best=i,score
    return int(winner)

def checked(X,k,seed,h=1.2,M=14,P=14,check=False):
    t0=time.perf_counter()
    n=len(X)
    shifts=np.exp(h*np.arange(-M,P+1))
    E,left,right=bounds(h,M,P)
    z=1.+shifts[:,None]
    weights=-h*shifts
    R=np.zeros((len(shifts),n))
    L=np.empty((len(shifts),k-1,n),dtype=float)
    ss=np.zeros(n)
    I=[seed]
    undecided=corrected=0
    for j in range(k-1):
        i=I[-1]
        col=X@X[i]
        ss+=col**2
        cross=(L[:,:j,i][:,None,:]@L[:,:j,:])[:,0,:]
        L[:,j,:]=(col[None,:]-cross)/np.sqrt(z-R[:,i,None])
        R+=L[:,j,:]**2
        scores=weights@np.log1p(-R/z)
        scores[I]=np.inf
        best=int(scores.argmin())
        upper=(scores[best]+left+right*ss[best])/(1-E)
        amb=np.flatnonzero(scores<=(upper+1e-11)*(1+E))
        if check:
            Y=X[I]
            tr=p.trace_h(np.linalg.eigvalsh(Y@Y.T))
            for l in np.flatnonzero(np.isfinite(scores)):
                Y=X[I+[l]]
                true=p.trace_h(np.linalg.eigvalsh(Y@Y.T))-tr
                assert scores[l]/(1+E)-1e-10<=true<= (scores[l]+left+right*ss[l])/(1-E)+1e-10
        if len(amb)>1:
            undecided+=1
            item=resolve(X,I,amb)
            corrected+=item!=best
            best=item
        I.append(best)
    return I,undecided,corrected,time.perf_counter()-t0

def data(path):
    X=load_food(path)
    Z=np.random.default_rng(2605).normal(size=(1000,1024))
    Z/=np.linalg.norm(Z,axis=1)[:,None]
    yield 'reviews',X,100,[0,37,87,211,423]
    yield 'digits',p.samples('digits'),50,[0,202,410,709,930]
    yield 'reviews',X,250,[0,37,87]
    yield 'gaussian',Z,250,[0,25,70]
    yield 'wine',p.samples('wine'),50,[0,7,83]
    yield 'lowrank',p.samples('small'),150,[0,11,79]
    yield 'patches',p.samples('patches'),50,[0,11,79]
    rng=np.random.default_rng(38)
    C=rng.normal(size=(75,512))
    B=C[rng.integers(0,len(C),20000)]+.25*rng.normal(size=(20000,512))
    B/=np.linalg.norm(B,axis=1)[:,None]
    yield 'clusters',B,100,[0]

def run(path):
    assert p.solver is not None
    with open('measurements.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['data','N','d','k','seed','method','time','fallback_steps','corrected','same','overlap','vendi','ordered_ids'])
        methods=['block','screen','quad29','logdet1','order2']
        for name,X,k,seeds in data(path):
            vals={m:[] for m in methods}
            for z,seed in enumerate(seeds):
                results={}
                for m in methods[z:]+methods[:z]:
                    if m=='quad29': I,c,corr,t=checked(X,k,seed)
                    elif m=='logdet1': I,c,corr,t=one(X,k,seed)
                    else:
                        I,_,t=select(X,k,seed,m)
                        c=corr=0
                    results[m]=(I,c,corr,t)
                T=results['block'][0]
                for m in methods:
                    I,c,corr,t=results[m]
                    row=[t,c,corr,int(I==T),len(set(I)&set(T)),value(X,I)]
                    vals[m].append(row)
                    out.writerow([name,*X.shape,k,seed,m,*row,' '.join(map(str,I))])
                f.flush()
            for m in methods:
                a=np.array(vals[m])
                print(name,k,m,'ms',round(1000*np.median(a[:,0]),2),'fallback changes match',a[:,1:4].sum(0).astype(int),'mean overlap percent, Vendi',round(100*a[:,4].mean()/k,2),round(a[:,5].mean(),5),flush=True)
if __name__=='__main__': run(sys.argv[1])
