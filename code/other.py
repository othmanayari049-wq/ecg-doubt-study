import pandas as pd, numpy as np
def states(d):
    """certain yes / certain no / doubtful for infarct, hypertrophy, ST-T; and all patients settled for any of them"""
    s=pd.read_csv('data/scp_statements.csv',index_col=0); dc=s[s.diagnostic==1].diagnostic_class; S={'INF':d.state.map({'MI':'Y','none':'N','doubt':'U','other':'x'}).to_numpy()}
    for c in('HYP','STTC'):
        K=set(dc.index[dc==c]); v=d.scp.map(lambda q:max([q[k] for k in q if k in K] or [-1])).to_numpy(); S[c]=np.where(v==100,'Y',np.where(v==-1,'N',np.where((v>0)&(v<100),'U','x')))
    held=np.zeros(len(d),bool)
    for c in S: held|=d.patient_id.isin(cohort(d,S[c]).patient).to_numpy()
    return S,held
def cohort(d,st):
    q=pd.DataFrame(dict(p=d.patient_id.to_numpy(),t=d.t.to_numpy(),s=st,e=d.index)); out=[]
    for p,g in q[q.p.isin(q.p[q.s=='U'])].groupby('p'):
        o=g[g.s.isin(['Y','N'])]
        if len(o): u=g[g.s=='U'].sort_values('t').iloc[0]; out.append((p,u.e,int((o.s=='Y').any())))
    return pd.DataFrame(out,columns=['patient','ecg','y'])
