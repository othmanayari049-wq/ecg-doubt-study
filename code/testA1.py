import numpy as np, pandas as pd, json
from use_network import score
from stats import boot
T=pd.read_parquet('mimic/test.parquet'); st=np.load('mimic/status.npy'); ok=st[:4000]==1; X=np.load('mimic/X.npy',mmap_mode='r'); s=score(np.array(X[:4000])).mean(0); np.save('mimic/A1_test.npy',s)
con=(T.n_certain>=3)&((T.share>=.8)|(T.share<=.2)); out={'usable':int(ok.sum())}
def rep(n,k,y): k=np.asarray(k)&ok; out[n]=boot(np.asarray(y)[k],s[k])+[int(np.asarray(y)[k].sum()),int(k.sum())]; print(n,out[n])
rep('nearest certain ECG',np.ones(4000,bool),T.near); rep('consensus',con,T.share>=.8); rep('nearest within 7 days',T.gap.abs()<=7,T.near); rep('nearest after 7 days',T.gap.abs()>7,T.near); rep('nearest later',T.gap>0,T.near)
A=pd.read_parquet('mimic/train.parquet'); q=np.random.default_rng(5).choice(np.where(st[4000:]==1)[0],3000,replace=False); a=score(np.array(X[4000+np.sort(q)])).mean(0); out['ordinary certain ECGs']=boot(A.y.to_numpy()[np.sort(q)],a); print('ordinary',out['ordinary certain ECGs']); json.dump(out,open('results/results_A1.json','w'),indent=1)
