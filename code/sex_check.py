"""Added after seeing the subgroup result: is the network weaker in women?"""
import os, json, numpy as np, pandas as pd, pyarrow.parquet as pq
from cohort import load, settled
from other import states, cohort
from stats import auc, boot
d,_,_=load(); r=settled(d); pos=pd.Series(range(len(d)),index=d.index); av=lambda n,k,c=None:np.mean([(np.load(f'sig/{n}{s}.npy') if c is None else np.load(f'sig/{n}{s}.npy')[:,c]) for s in range(k)],0)
i=pos[r.ecg].to_numpy(); y=r.y.to_numpy(); fem=(d.sex==1).to_numpy(); O={}
def diff(y,s,f,cl=None,n=2000):
    y,s,f=map(np.asarray,(y,s,f)); g=np.random.default_rng(0); B=[]; c=np.arange(len(y)) if cl is None else np.unique(cl,return_inverse=True)[1]; ix=[np.where(c==k)[0] for k in range(c.max()+1)]
    while len(B)<n:
        j=np.concatenate([ix[k] for k in g.integers(0,len(ix),len(ix))]); a,b=j[~f[j]],j[f[j]]
        if 0<y[a].sum()<len(a) and 0<y[b].sum()<len(b): B.append(auc(y[a],s[a])-auc(y[b],s[b]))
    m,w=~f,f; return dict(men=[round(auc(y[m],s[m]),3),int(y[m].sum()),int(m.sum())],women=[round(auc(y[w],s[w]),3),int(y[w].sum()),int(w.sum())],diff=[round(auc(y[m],s[m])-auc(y[w],s[w]),3)]+np.percentile(B,[2.5,97.5]).round(3).tolist())
main=av('score',5); O['main network, 414']=diff(y,main[i],fem[i]); O['doctor-label network, 414']=diff(y,av('doctor_score',5,0)[i],fem[i]); O['three-finding network, 414']=diff(y,av('multi_score',5,0)[i],fem[i])
z=np.load('sig/founder.npz'); q=pd.Series(range(len(z['ecg'])),index=z['ecg']); T=[l.strip() for l in open(os.environ.get('ECGFOUNDER','ECGFounder')+'/tasks.txt')]; K=[k for k,t in enumerate(T) if t in('SEPTAL INFARCT','ANTERIOR INFARCT','LATERAL INFARCT','ANTEROSEPTAL INFARCT','ANTEROLATERAL INFARCT','INFERIOR INFARCT','INFERIOR-POSTERIOR INFARCT','POSTERIOR INFARCT')]; O['ECGFounder unchanged, 414']=diff(y,z['logit'][q[r.ecg].to_numpy()][:,K].max(1),fem[i])
O['wording, 414']=diff(y,r.lik.to_numpy(),fem[i])
c=~d.patient_id.isin(r.patient).to_numpy()&d.state.isin(['MI','none']).to_numpy()&(d.strat_fold==10).to_numpy(); O['ordinary certain ECGs']=diff((d.state=='MI').to_numpy()[c].astype(int),main[c],fem[c],d.patient_id.to_numpy()[c])
S,_=states(d); M=np.mean([np.load(f'sig/multi_score{s}.npy') for s in range(5)],0)
for j,n in((1,'HYP'),(2,'STTC')): h=cohort(d,S[n]); p=pos[h.ecg].to_numpy(); O['doubtful '+n]=diff(h.y,M[p,j],fem[p])
t=pq.read_table('sig/ptb.parquet',columns=['sex']).to_pydict()['sex']; p=np.load('sig/ptb_scores.npz'); k=(p['mi']|p['hc'])&np.array([str(x)[:1].lower() in 'mf' for x in t]); f=np.array([str(x)[:1].lower()=='f' for x in t]); O['PTB infarct vs healthy']=diff(p['mi'][k].astype(int),p['s'][k],f[k],p['c'][k])
m=d.loc[r.ecg]; dg=lambda k:{'n':int(k.sum()),'confirmed':round(float(y[k].mean()),3),'age':float(np.median(m.age[k].clip(upper=90))),'wall inferior only':round(float(m.scp[k].map(lambda a:any(x in('IMI','ILMI','IPLMI','IPMI') for x in a) and not any(x in('ASMI','AMI','ALMI','LMI') for x in a)).mean()),2),'lik15':round(float((r.lik.to_numpy()[k]==15).mean()),2)}
O['who']={'men':dg(~fem[i]),'women':dg(fem[i])}
from sklearn.linear_model import LogisticRegression
tr=~d.patient_id.isin(r.patient).to_numpy()&d.state.isin(['MI','none']).to_numpy()&(d.strat_fold<=8).to_numpy(); O['training infarcts']={'men':int(((d.state=='MI').to_numpy()&tr&~fem).sum()),'women':int(((d.state=='MI').to_numpy()&tr&fem).sum())}
json.dump(O,open('results/results_sex.json','w'),indent=1); [print(k,v) for k,v in O.items()]
