"""Subgroups of the 414 patients with three decimals, and what a high score means on certain ECGs of fold 10."""
import json, numpy as np, pandas as pd
from cohort import load, settled
from stats import boot
d,_,_=load(); r=settled(d); pos=pd.Series(range(len(d)),index=d.index); net=np.mean([np.load(f'sig/score{k}.npy') for k in range(5)],0); s=net[pos[r.ecg]]; y=r.y.to_numpy(); m=d.loc[r.ecg]; o=d.loc[r.other]
fam=lambda q:q.device.str.replace(r'\s+',' ',regex=True).str.strip().str.replace(r'^AT-6.*','AT-6 family',regex=True).str.replace(r'^CS-12.*','CS-12 family',regex=True).str.replace(r'^CS100 3.*','CS100 3',regex=True).to_numpy()
a,b=fam(m),fam(o); g=r.gap.to_numpy(); K={f'wording {l}':r.lik.to_numpy()==l for l in(15,35,50,80)}; K.update({f'device {v}':a==v for v in('AT-6 family','CS-12 family','CS100 3')}); K.update({'settled on another device type':m.device.str.strip().to_numpy()!=o.device.str.strip().to_numpy(),'settled within 7 days':abs(g)<=7,'settled after 7 days':abs(g)>7,'settling ECG later':g>0,'settling ECG earlier':g<=0,'no patients with both kinds':~r.mixed.to_numpy(bool)})
O={n:boot(y[k],s[k])+[int(y[k].sum()),int(k.sum())] for n,k in K.items()}; J=json.load(open('results/results.json'))
for n,v in O.items():
    q=J.get('check: '+n) or J['check: '+n+' %']; print(n,v,'first run',q)
lo,hi=json.load(open('results/results_2.json'))['F']['thresholds (score)']; k=~d.patient_id.isin(r.patient).to_numpy()&d.state.isin(['MI','none']).to_numpy()&(d.strat_fold==10).to_numpy(); t=(d.state=='MI').to_numpy(); A=k&(net>=hi); L=k&(net<lo)
O['certain ECGs above high']=[int((A&t).sum()),int(A.sum())]; O['certain ECGs below low']=[int((L&t).sum()),int(L.sum())]; O['sens high']=[float((net[k&t]>=hi).mean()),float((s[y==1]>=hi).mean())]; O['spec low']=[float((net[k&~t]<lo).mean()),float((s[y==0]<lo).mean())]; print({n:O[n] for n in list(O)[-4:]}); json.dump(O,open('results/results_subgroups.json','w'),indent=1)
