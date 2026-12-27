import pandas as pd, ast, numpy as np
def load():
    d=pd.read_csv('data/ptbxl_database.csv',index_col='ecg_id'); s=pd.read_csv('data/scp_statements.csv',index_col=0)
    mi=[k for k,v in s[s.diagnostic==1].diagnostic_class.items() if v=='MI']; inj=[k for k in mi if k.startswith('INJ')]; inf=[k for k in mi if k not in inj]
    d['scp']=d.scp_codes.map(ast.literal_eval)
    m=lambda q,K:max([q[k] for k in K if k in q] or [-1])
    d['inf']=d.scp.map(lambda q:m(q,inf)); d['inj']=d.scp.map(lambda q:m(q,inj)); d['norm']=d.scp.map(lambda q:q.get('NORM',-1)); d['t']=pd.to_datetime(d.recording_date)
    d['state']=np.where(d.inf==100,'MI',np.where((d.inf==-1)&(d.inj==-1),'none',np.where((d.inf>0)&(d.inf<100),'doubt','other')))
    return d,inf,inj
def settled(d):
    R=[]
    for p,g in d.groupby('patient_id'):
        u=g[g.state=='doubt'].sort_values(['t','inf'])
        o=g[g.state.isin(['MI','none'])]
        if len(u) and len(o):
            i=u.index[0]; y=int((o.state=='MI').any()); k=o[o.state==('MI' if y else 'none')]; dt=(k.t-g.t[i]).dt.total_seconds()/86400; j=dt.abs().idxmin()
            R.append(dict(patient=p,ecg=i,y=y,other=j,gap=dt[j],lik=g.inf[i],mixed=y and (o.state=='none').any(),other_norm=g.norm[j]>=80))
    return pd.DataFrame(R)
if __name__=='__main__':
    d,inf,inj=load(); print(inf,inj); print(d.state.value_counts().to_dict())
    r=settled(d); print(len(r),r.y.value_counts().to_dict(),'mixed',r.mixed.sum()); print(pd.crosstab(r.lik,r.y)); print(r.groupby('y').gap.describe().round(0)); print('settled by later ECG',(r.gap>0).mean().round(2))
