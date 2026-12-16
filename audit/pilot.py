"""Pilot for finite-pool greedy order-1 Vendi selection. Run from this directory.
Compile the optional LAPACK helper as documented in README.md. Timings are CPU
wall times for selection, excluding feature preparation and reference checks.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import ctypes as ct
from pathlib import Path
import time
import numpy as np
from scipy.special import xlogy
from sklearn.datasets import load_digits, load_sample_images, load_wine

ROOT = Path(__file__).resolve().parent
GUARD = 1e-9
if (ROOT / 'secular.so').exists():
    solver = ct.CDLL(str(ROOT / 'secular.so')).solve
    solver.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p]*7
    solver.restype = ct.c_int
else:
    solver = None


def samples(name):
    if name == 'digits':
        x = load_digits().data
    elif name == 'patches':
        a, b = load_sample_images().images
        rng = np.random.default_rng(3232)
        n = 4000
        rows, cols = rng.integers(0, 410, n), rng.integers(0, 620, n)
        x = np.stack([(a if i % 2 else b)[r:r+16, c:c+16].ravel()
                      for i, (r,c) in enumerate(zip(rows, cols))]).astype(float)
    elif name == 'wine':
        x = load_wine().data
    elif name == 'isotropic':
        x = np.random.default_rng(82).standard_normal((3000,512))
    elif name == 'decay':
        x = np.random.default_rng(46).standard_normal((4096,128))*np.geomspace(1,.01,128)+.1
    elif name == 'small':
        x = np.random.default_rng(36).standard_normal((3000,8))
    else:
        raise ValueError(name)
    return np.ascontiguousarray(x / np.linalg.norm(x, axis=1, keepdims=True))


def trace_h(e):
    z = e.clip(min=0)
    return xlogy(z,z).sum(-1)


def lower(w, lam, bins=16):
    """Jensen lower bound. Inputs are squared projections and nonzero eigenvalues."""
    t = np.geomspace(1.e-5, 1.e4, bins+1)[:, None]
    dt = np.diff(t, axis=0)
    v = lam[None, :]
    y = (v-1)/(t+1)
    with np.errstate(invalid="ignore"):
        ratio = np.where(abs(y) < 1e-8, 1-.5*y, np.log1p(y)/y)
    tail = (v/(t+1))*ratio
    integral = (tail[:-1]-tail[1:]) @ w.T
    avg = np.minimum(integral/dt, 1-1e-12)
    # Omit the small positive left tail. Use -log(1-u) >= u on the right.
    return (-dt*np.log1p(-avg)).sum(0) + tail[-1] @ w.T


def score_block(lam,w,lo,order,stale,best):
    """Evaluate in increasing lower-bound order until no remaining item can win."""
    if solver is not None:
        winner, inc = ct.c_int(-1), ct.c_double(best)
        z = solver(len(order),len(lam),lam.ctypes.data,w.ctypes.data,
                   order.ctypes.data,lo.ctypes.data,stale.ctypes.data,
                   ct.byref(winner),ct.byref(inc))
        if z < 0:
            raise ArithmeticError(f'LAPACK or bound check failed, code {z}')
        return z,winner.value,inc.value
    # Slower NumPy fallback, operating in the same reduced eigenbasis.
    base = trace_h(lam)
    diag = np.diag(np.r_[0.,lam])
    winner, count = -1, 0
    for j in order:
        if lo[j] > best + GUARD:
            break
        u = np.sqrt(np.r_[max(0.,1-w[j].sum()), w[j]])
        value = trace_h(np.linalg.eigvalsh(diag+np.outer(u,u))) - base
        if value+GUARD < lo[j]:
            raise ArithmeticError('Bound exceeded exact penalty')
        stale[j] = value
        count += 1
        if value < best:
            winner,best = j,value
    return count,winner,best


def select(X,k,seed,mode,bins=16,cached=True):
    """lazy = stale scores, block = lazy with on-demand blocks of projections,
    screen = stale scores and Jensen bounds. All share the same solver.
    """
    start = time.perf_counter()
    n,d = X.shape
    selected, stale, nsolved = [seed], np.zeros(n), 0
    available = np.ones(n, dtype=bool)
    if cached:
        maxrank = min(d,k)
        Q = np.empty((maxrank,d))
        C = np.empty((n,maxrank))
        rank = 0
    for step in range(1,k):
        last = selected[-1]
        available[last] = False
        ids = np.flatnonzero(available)
        if cached:
            # Two projection passes form an incremental QR basis. Each new
            # direction needs a single pass over the complete feature matrix.
            if rank < maxrank:
                v = X[last].copy()
                for _ in range(2):
                    v -= (Q[:rank] @ v) @ Q[:rank]
                nv = np.linalg.norm(v)
                if nv > 1.e-12:
                    Q[rank] = v/nv
                    C[:,rank] = X @ Q[rank]
                    rank += 1
            features = C[:,:rank]
        else:
            features = X
        _,s,vt = np.linalg.svd(features[selected],full_matrices=False)
        keep = s > 1e-7
        lam = (s[keep][::-1]**2).copy()
        vecs = np.ascontiguousarray(vt[keep][::-1].T)
        best,winner = np.inf,-1
        if mode == 'block':
            ids = ids[np.argsort(stale[ids])]
            block = 128
        else:
            block = len(ids)
        for start_id in range(0,len(ids),block):
            J = ids[start_id:start_id+block]
            if mode == 'block' and stale[J[0]] > best + GUARD:
                break
            w = np.ascontiguousarray((features[J] @ vecs)**2)
            vals = stale[J]
            lo = vals.copy()
            if mode == 'screen':
                lo = np.maximum(lo, lower(w,lam,bins))
            order = (np.arange(len(J),dtype=np.int32) if mode=='block'
                     else np.argsort(lo).astype(np.int32))
            count,local,best = score_block(lam,w,lo,order,vals,best)
            stale[J] = vals
            nsolved += count
            if local >= 0:
                winner = J[local]
            if count < len(J):
                break
        assert winner >= 0
        selected.append(int(winner))
    return selected,nsolved,time.perf_counter()-start


def check(X,sel,bins=16):
    """Independent exhaustive Gram reference. Also test each bound, even for pruned candidates."""
    smallest_gap, largest_excess = np.inf,-np.inf
    nchecked = 0
    for k in range(1,len(sel)):
        ids = np.setdiff1d(np.arange(len(X)),sel[:k],assume_unique=True)
        P = X[sel[:k]]
        _,s,V = np.linalg.svd(P,full_matrices=False)
        idx = s>1e-7
        lb = lower((X[ids] @ V[idx].T)**2, s[idx]**2, bins)
        base = trace_h(np.linalg.eigvalsh(P @ P.T))
        scores = []
        for i in range(0,len(ids),256):
            Y = X[ids[i:i+256]]
            G = np.empty((len(Y),k+1,k+1))
            G[:,0,0] = 1
            G[:,0,1:] = G[:,1:,0] = Y @ P.T
            G[:,1:,1:] = P @ P.T
            scores.extend(trace_h(np.linalg.eigvalsh(G))-base)
        scores = np.array(scores)
        j = scores.argmin()
        if ids[j] != sel[k]:
            raise ArithmeticError(f'Reference disagrees at step {k}')
        smallest_gap = min(smallest_gap,np.partition(scores,1)[1]-scores[j])
        largest_excess = max(largest_excess,(lb-scores).max())
        nchecked += len(ids)
    if largest_excess > GUARD:
        raise ArithmeticError('Failed lower-bound audit')
    return nchecked,smallest_gap,largest_excess


def run():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true',help='also run exhaustive validation on two digit starts')
    p.add_argument('--out',default='timings.csv')
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--uncached',action='store_true')
    p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    print('Scorer', 'LAPACK DLAED4' if solver else 'NumPy fallback',flush=True)
    cases=[('digits',50,[0,202,410,709,930,1203,1448,1679,1768,102])]
    cases += [(name,k,[0,7,14]) for name,k in [('patches',50),('wine',50),('isotropic',50),('decay',100),('small',150)]]
    if args.quick:
        cases=[('digits',50,[0])]
    with open(args.out,'w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['data','N','d','k','first','rep','cache','method','calls','seconds','ordered_ids'])
        for name,k,seeds in cases:
            X=samples(name)
            methods=['lazy','block','screen']
            select(X,6,seeds[0],'screen',cached=not args.uncached)
            summary={m:[] for m in methods}
            for ix,seed in enumerate(seeds):
                ref=None
                for rep in range(args.repeat):
                    start=(ix+rep)%3
                    for m in methods[start:]+methods[:start]:
                        sel,num,tm=select(X,k,seed,m,cached=not args.uncached)
                        if ref is None:
                            ref=sel
                        if sel!=ref:
                            raise ArithmeticError(f'Disagreement on {name}, seed {seed}, method {m}')
                        summary[m].append((num,tm))
                        out.writerow([name,*X.shape,k,seed,rep,int(not args.uncached),m,num,tm,' '.join(map(str,sel))])
                        f.flush()
                if args.check and name=='digits' and seed in [0,410]:
                    print('Independent audit',name,seed,check(X,ref),flush=True)
            print(name,{m:np.median(v,axis=0).round(5).tolist() for m,v in summary.items()},flush=True)


if __name__=='__main__':
    run()
