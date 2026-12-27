"""Added after results: does the whole coded report of the doubtful ECG already contain the answer?"""
import numpy as np, pandas as pd, json, sys
sys.argv=['x']; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import corrected as c
codes=sorted({k for q in c.m.scp for k in q}); M=np.array([[q.get(k,-1)/100 if k in q else 0 for k in codes] if 0 else [1.0*(k in q)*max(q.get(k,0),1)/100 if k in q else 0 for k in codes] for q in c.m.scp]); M=M[:,(M>0).sum(0)>=8]
ax=pd.get_dummies(c.m.heart_axis.fillna('none')).to_numpy(float); full=np.column_stack([c.rec,M,(M>0),ax]); print('report features',full.shape[1])
c.rec=full; both=c.doc(c.m)&c.doc(c.o)
out={'all':c.run(np.ones(len(c.y),bool),'ALL, record = full coded report',rf=True),'doctor':c.run(both,'DOCTOR-READ, record = full coded report',rf=True)}
json.dump(out,open('results/results_full_report.json','w'),indent=1)
for n,k in (('all',np.ones(len(c.y),bool)),('doctor-read',both)):
    s,y=c.s[k],c.y[k]; q=np.quantile(s,[1/3,2/3]); b=np.digitize(s,q); print(n,'confirmed by third of network score:',[f'{y[b==i].sum()}/{(b==i).sum()} = {y[b==i].mean():.0%}' for i in range(3)])
