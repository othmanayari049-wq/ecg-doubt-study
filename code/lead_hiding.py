"""Descriptive: hide lead groups; same or different reader"""
import numpy as np, json
from cohort import load, settled
from use_network import score
from stats import auc
d,_,_=load(); r=settled(d); pos={e:i for i,e in enumerate(d.index)}; i=[pos[e] for e in r.ecg]; X=np.load('sig/X.npy',mmap_mode='r')[i]; y=r.y.to_numpy(); sc=d.scp.loc[r.ecg]
inf=sc.map(lambda q:any(k in('IMI','ILMI','IPLMI','IPMI') for k in q)).to_numpy(); ant=sc.map(lambda q:any(k in('ASMI','AMI','ALMI','LMI') for k in q)).to_numpy(); out={}
for n,h in (('all leads',[]),('without II, III, aVF',[1,2,5]),('without V1 to V4',[6,7,8,9]),('without I, aVL, V5, V6',[0,4,10,11])):
    Z=np.array(X); Z[:,h]=0; s=score(Z).mean(0); out[n]={k:[round(auc(y[m],s[m]),3),int(m.sum())] for k,m in(('all',np.ones(len(y),bool)),('doubt about inferior wall only',inf&~ant),('doubt about anterior or lateral wall only',ant&~inf))}
a,b=d.loc[r.ecg].validated_by.to_numpy(),d.loc[r.other].validated_by.to_numpy(); k=~np.isnan(a)&~np.isnan(b); s=np.mean([np.load(f'sig/score{q}.npy') for q in range(5)],0)[i]
out['reader']={n:[round(auc(y[q],s[q]),3),int(y[q].sum()),int(q.sum())] for n,q in(('same',k&(a==b)),('different',k&(a!=b)))}; json.dump(out,open('results/results_G.json','w'),indent=1); print(json.dumps(out,indent=1))
