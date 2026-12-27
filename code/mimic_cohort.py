import pandas as pd, numpy as np, re, os
HEDGE=r'possib|probab|cannot rule out|can not rule out|may be|consider|suggest|suspect|borderline|\?'
SKIP=r'reciprocal to|reflect the infarct|associated with|due to infarct|additional evidence'
ACUTE=r'acute(?!.*undetermined)|recent|evolving|\binjury\b|st elev|st dep|elevation mi|myocardial infarct'
def cls(s):
    """none / sure / doubt / other for one report line"""
    if not isinstance(s,str): return None
    t=s.lower()
    if re.search(SKIP,t): return 'other'
    if re.search(r'infarct|\bmi\b|\binjury\b',t):
        if re.search(ACUTE,t): return 'other'
        return 'doubt' if re.search(HEDGE,t) else 'sure'
    return None
LOC=['inferior','anterior','anteroseptal','septal','lateral','posterior','extensive','anterolateral']
def load(cache='mimic/states.parquet'):
    if os.path.exists(cache): return pd.read_parquet(cache)
    d=pd.read_csv('mimic/machine_measurements.csv',low_memory=False); R=[c for c in d if c.startswith('report_')]; m={}
    for c in R:
        for v in d[c].dropna().unique(): m.setdefault(v,cls(v))
    K=pd.DataFrame({c:d[c].map(m) for c in R}); h={k:(K==k).any(axis=1) for k in('sure','doubt','other')}
    txt=d[R].fillna('').agg(' | '.join,axis=1); bad=txt.str.contains('all 12 leads are missing|lead.* missing|suspect.*lead|unsuitable|reversal|paced|pacemaker|no further analysis|poor quality|data quality',case=False)
    d['state']=np.where(h['sure'],'MI',np.where(h['doubt'],'doubt',np.where(h['other'],'other','none'))); d['bad']=bad
    dl=pd.Series('',index=d.index)
    for c in R: q=K[c]=='doubt'; dl=dl.where(~q,dl+' | '+d[c].fillna(''))
    d['doubt_text']=dl.str.lower(); d['n_other']=h['other']; r=pd.read_csv('mimic/record_list.csv')[['study_id','path']]; d=d.merge(r,on='study_id')
    d['t']=pd.to_datetime(d.ecg_time); d=d.drop(columns=R); d.to_parquet(cache); return d
def settled(d):
    d=d[~d.bad].sort_values(['subject_id','t','study_id']); g=d.groupby('subject_id'); keep=d[d.subject_id.isin(d[d.state=='doubt'].subject_id.unique())]; out=[]
    for p,q in keep.groupby('subject_id'):
        i=q.index[(q.state=='doubt').to_numpy()][0]; o=q[q.state.isin(['MI','none'])]
        if len(o)==0: continue
        dt=((o.t-q.t[i]).dt.total_seconds()/86400); a=dt.abs(); j=a.idxmin(); y=(o.state=='MI')
        out.append((p,q.study_id[i],i,int(o.state[j]=='MI'),dt[j],len(o),y.mean()))
    return pd.DataFrame(out,columns='patient study row near gap n_certain share'.split())
if __name__=='__main__':
    d=load(); print(d.state.value_counts().to_dict(),'flagged technical',d.bad.sum()); r=settled(d); r.to_parquet('mimic/settled.parquet')
    print('settled patients',len(r),'nearest = infarct',r.near.sum(),r.near.mean().round(3)); c=r[(r.n_certain>=3)&((r.share>=.8)|(r.share<=.2))]; print('consensus (3+ others, 80 % agree)',len(c),'infarct',(c.share>=.8).sum()); print('gap days',r.gap.abs().describe().round(1).to_dict())
    x=d.loc[r.row]; print(x.doubt_text.str.strip(' |').value_counts().head(12)); k=d[~d.bad&d.state.isin(['MI','none'])&~d.subject_id.isin(r.patient)]; print('certain ECGs from other patients',k.state.value_counts().to_dict(),'patients',k.groupby('state').subject_id.nunique().to_dict())
    from collections import Counter
    t=pd.read_csv('mimic/machine_measurements.csv',usecols=lambda c:c.startswith('report_'),low_memory=False); C=Counter()
    for c in t:
        for v,n in t[c].dropna().value_counts().items():
            z=cls(v); 
            if z: C[z,v]+=n
    for z in('sure','doubt','other'): print(z,[(v,n) for (a,v),n in C.most_common() if a==z][:14])
