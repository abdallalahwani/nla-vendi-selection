"""Exploratory evaluation with a fixed, untrained 1-nearest-neighbour rule."""
from testq import one,checked
from audit import np, select, load_food, value, p, sys, csv
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import balanced_accuracy_score,accuracy_score

def facility(x,k,seed):
    # Maximize the sum of the best similarities to a selected point.
    # The same fixed first point as in the other methods.
    gram=x@x.T
    I=[seed]
    best=gram[seed,:].copy()
    for _ in range(k-1):
        gain=np.maximum(gram-best,0.).sum(1)
        gain[I]=-np.inf
        I.append(int(np.argmax(gain)))
        best=np.maximum(best,gram[I[-1],:])
    return I

def evaluate(name,X,y,k,w):
    print(name,X.shape,np.unique(y,return_counts=True))
    summary={}
    for s,(tr,te) in enumerate(StratifiedShuffleSplit(n_splits=10,test_size=.25,random_state=2210).split(X,y)):
        x=X[tr]
        xt=X[te]
        for m in ['screen','logdet1','order2','facility','random']:
            I=facility(x,k,0) if m=='facility' else one(x,k,0)[0] if m=='logdet1' else select(x,k,0,m)[0]
            if m=='screen': assert I==checked(x,k,0)[0]
            pred=y[tr[I]][np.argmax(xt@x[I].T,axis=1)]
            vals=[value(x,I),balanced_accuracy_score(y[te],pred),accuracy_score(y[te],pred)]
            w.writerow([name,s,m,*vals])
            summary.setdefault(m,[]).append(vals)
    for m,v in summary.items():
        print(m,'mean',np.array(v).mean(0).round(5),'std',np.array(v).std(0).round(5),
              'screen wins',sum(np.array(summary['screen'])[:,1]>np.array(v)[:,1]),flush=True)

if __name__=='__main__':
    X=load_food(sys.argv[1])
    raw=np.fromfile(sys.argv[1],dtype='<f4').reshape(-1,1536)
    keep=np.sort(np.unique(raw,axis=0,return_index=True)[1])
    y=np.loadtxt(sys.argv[2],dtype=int)[keep]
    good=y!=3
    with open("task_results.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["input","split","method","vendi","balanced","accuracy"])
        evaluate('reviews',X[good],(y[good]>=4).astype(int),50,w)
        evaluate('digits',p.samples('digits'),p.load_digits().target,50,w)
