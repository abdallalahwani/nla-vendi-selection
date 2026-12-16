"""Stress-test the finite-precision choice of the second element.
For unit e1 and a second vector u the optimal second element minimizes |u[0]|.
"""
from pilot import np, select, csv
if __name__ == "__main__":
    with open("edge.csv","w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["separation","correct_blocks","correct_screen","disagreements","trials"])
        for eps in [1e-4,1e-8,1e-10,1e-12,1e-14,1e-16]:
            blocks=screens=dif=0
            for seed in range(100):
                rng=np.random.default_rng(seed)
                X=rng.normal(size=(101,32))
                X[0,:]=0; X[0,0]=1
                X[1:,0]=0; X[1:]/=np.linalg.norm(X[1:],axis=1,keepdims=True)
                cos=.4+eps*rng.permutation(100)
                X[1:]*=np.sqrt(1-cos**2)[:,None]
                X[1:,0]=cos
                true=int(np.argmin(cos))+1
                b=select(X,2,0,'block')[0][1]
                s=select(X,2,0,'screen')[0][1]
                blocks+=b==true; screens+=s==true; dif+=s!=b
            print(eps,blocks,screens,dif,flush=True)
            out.writerow([eps,blocks,screens,dif,100])
