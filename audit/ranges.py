from audit import np,run
X=np.random.default_rng(2605).normal(size=(1000,1024))
X=X/np.linalg.norm(X,axis=1,keepdims=True)
run("gauss.csv",[("gaussian1024",X,k,[0,25,70]) for k in (20,50,100,250)],['block','screen','linear','stochastic','order2'],rep=1)
