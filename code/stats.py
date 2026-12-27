import numpy as np
from sklearn.metrics import roc_auc_score
def auc(y,s): return roc_auc_score(y,s)
def boot(y,s,cl=None,n=2000,seed=0):
    y,s=np.asarray(y),np.asarray(s); g=np.random.default_rng(seed); o=np.argsort(s,kind='stable'); y=y[o]; s=s[o]; _,rk=np.unique(s,return_inverse=True); c=np.arange(len(y)) if cl is None else np.unique(np.asarray(cl)[o],return_inverse=True)[1]; m=c.max()+1; out=[]
    while len(out)<n:
        w=np.bincount(g.integers(0,m,m),minlength=m)[c].astype(float); p=np.bincount(rk,w*(y==1)); q=np.bincount(rk,w*(y==0))
        if p.sum()*q.sum()>0: out.append((p*(np.cumsum(q)-q/2)).sum()/(p.sum()*q.sum()))
    return [round(float(auc(y,s)),3)]+np.percentile(out,[2.5,97.5]).round(3).tolist()
