import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from cohort import load, settled
d,_,_=load(); r=settled(d); pos=pd.Series(range(len(d)),index=d.index); S=np.stack([np.load(f'sig/score{s}.npy') for s in range(5)]); net=S.mean(0); L=[json.load(open(f'sig/log{s}.json')) for s in range(5)]; out={}
out_=~d.patient_id.isin(r.patient).to_numpy(); c=d.state.isin(['MI','none']).to_numpy(); f=(d.strat_fold==10).to_numpy(); t=out_&c&f
print('ordinary test, fold 10, certain ECGs: AUC',round(auc((d.state=='MI')[t],net[t]),3),'n',t.sum(),'| per seed',[round(l['test'],3) for l in L])
m=d.loc[r.ecg]; y=r.y.to_numpy(); s=net[pos[r.ecg]]; fam=m.device.str.replace(r'\s+',' ',regex=True).str.replace(r'^AT-6.*','AT-6 family',regex=True).str.replace(r'^CS-12.*','CS-12 family',regex=True).str.strip()
site=m.site.where(m.site.isin([0,1,2]),9)
word=pd.get_dummies(r.lik.astype(int).astype(str)).to_numpy(float)
base=np.column_stack([word,m.age.clip(upper=90),m.sex,pd.get_dummies(fam).to_numpy(float),pd.get_dummies(site).to_numpy(float),m.validated_by_human.astype(float)])
def oof(X,reps=20): return np.mean([cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=5000)),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=k),method='decision_function') for k in range(reps)],0)
P={'network':s,'wording only':oof(word),'record details':oof(base),'record details + network':oof(np.column_stack([base,s])),'wording + network':oof(np.column_stack([word,s])),'age only':oof(m[['age']].to_numpy(float))}
g=np.random.default_rng(0); I=[g.integers(0,len(y),len(y)) for _ in range(2000)]
ci=lambda F:np.percentile([F(i) for i in I],[2.5,97.5]).round(3).tolist()
for k,p in P.items(): out[k]=[round(auc(y,p),3)]+ci(lambda i:auc(y[i],p[i])); print(f'{k:26s} AUC {out[k][0]:.3f}  95% {out[k][1:]}')
for a,b in (('record details + network','record details'),('network','record details'),('network','wording only')):
    v=round(auc(y,P[a])-auc(y,P[b]),3); k=f'gain: {a} minus {b}'; out[k]=[v]+ci(lambda i:auc(y[i],P[a][i])-auc(y[i],P[b][i])); print(f'{k:60s} {v:+.3f} {out[k][1:]}')
print('per seed on settled group',[round(auc(y,x[pos[r.ecg]]),3) for x in S])
print('\nchecks (network alone)')
def sub(n,k):
    k=np.asarray(k); a,b=(y[k]==1).sum(),(y[k]==0).sum()
    if min(a,b)<5: print(f'{n:44s} too few ({a}/{b})'); return
    q=np.where(k)[0]; h=np.random.default_rng(1); B=[]
    while len(B)<1000:
        i=h.choice(q,len(q)); 
        if 0<y[i].sum()<len(i): B.append(auc(y[i],s[i]))
    v=[round(auc(y[k],s[k]),3)]+np.percentile(B,[2.5,97.5]).round(2).tolist(); out['check: '+n]=v+[int(a),int(b)]; print(f'{n:44s} AUC {v[0]:.3f} [{v[1]}, {v[2]}]  confirmed {a}, not {b}')
for l in (15,35,50,80): sub(f'wording {l} %',r.lik==l)
for v in sorted(fam.unique()): sub('device '+v,fam==v)
od=d.device.loc[r.other].to_numpy(); sub('settled on another device type',od!=m.device.to_numpy()); sub('settled on same device type',od==m.device.to_numpy())
sub('settled within 7 days',r.gap.abs()<=7); sub('settled after 7 days',r.gap.abs()>7); sub('settling ECG later',r.gap>0); sub('settling ECG earlier',r.gap<0); sub('no patients with both kinds',~r.mixed.astype(bool))
print('confirmed vs settled as clearly NORMAL',end=' '); k=(y==1)|r.other_norm.to_numpy(); print(round(auc(y[k],s[k]),3),k.sum())
print('\ncan the network score tell devices apart among certain no-infarct test ECGs?'); q=t&(d.state=='none').to_numpy()
for v in ('CS100    3','CS-12   E','AT-6     6'): print(v,round(auc((d.device==v)[q],net[q]),3))
r.assign(score=s).to_csv('results/results_settled.csv',index=False); json.dump(out,open('results/results.json','w'),indent=1)
