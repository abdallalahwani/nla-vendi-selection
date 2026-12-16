"""Independent dense numerical check of the finite quadrature intervals."""
from testq import select, load_food, np, p, checked, sys
if __name__=='__main__':
    X=load_food(sys.argv[1])
    for name,Y,k in [('reviews',X,50),('digits',p.samples('digits'),30),('wine',p.samples('wine'),40)]:
        I,unc,_,_=checked(Y,k,0,check=True)
        assert I==select(Y,k,0,'block')[0]
        print(name,k,'checked',(k-1)*len(Y)-k*(k-1)//2,'candidate penalties incl. skipped, tol 1e-10; calls to fallback',unc,flush=True)
    # Unambiguous through interval checks in exact arithmetic only.
    # At the second pick, the true winner minimizes |cos| for unit vectors.
    for sep in [1e-8,1e-12,1e-14,1e-16]:
        ok=0
        ambiguous=0
        for seed in range(100):
            rng=np.random.default_rng(seed)
            Y=rng.normal(size=(101,32))
            Y[0]=0; Y[0,0]=1
            Y[1:,0]=0
            Y[1:]/=np.linalg.norm(Y[1:],axis=1,keepdims=True)
            cos=.4+sep*rng.permutation(100)
            Y[1:]*=np.sqrt(1-cos**2)[:,None]
            Y[1:,0]=cos
            ref=int(cos.argmin())+1
            I,c,_,_=checked(Y,2,0)
            ambiguous+=c
            ok+=I[1]==ref
        print('separation',sep,'trials',100,'intended winner',ok,'fallback',ambiguous,flush=True)
