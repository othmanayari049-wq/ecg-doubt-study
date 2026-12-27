"""US result again: own text rules, plain csv reading, rank-sum AUC; plus leak checks."""
import csv, numpy as np, pandas as pd, json
from datetime import datetime
T=pd.read_parquet('mimic/test.parquet'); want={int(p) for p in T.patient}; ok=np.load('mimic/status.npy')[:4000]==1
H=('possib','probab','cannot rule','can not rule','may be','consider','suggest','suspect','borderline','?'); A=('acute','recent','evolving','injury','st elev','st dep','elevation mi','myocardial infarct'); BAD=('all 12 leads are missing','suspect','unsuitable','reversal','paced','pacemaker','no further analysis','poor quality','data quality','missing')
def line(t):
    t=t.lower(); w=t.replace('*',' ').replace(',',' ').split()
    if 'infarct' not in t and 'mi' not in w and 'injury' not in w: return None
    if any(k in t for k in('reciprocal to','reflect the infarct','associated with','due to infarct','additional evidence')) or any(k in t for k in A): return 'o'
    return 'd' if any(k in t for k in H) else 's'
P={}
for q in csv.DictReader(open('mimic/machine_measurements.csv')):
    p=int(q['subject_id'])
    if p not in want: continue
    L=[q[f'report_{k}'] for k in range(18) if q[f'report_{k}']]; full=' | '.join(L).lower(); c={line(x) for x in L}
    if any(k in full for k in('all 12 leads are missing','unsuitable','reversal','paced','pacemaker','no further analysis','poor quality','data quality')) or any(('lead' in x.lower() and('missing' in x.lower() or 'suspect' in x.lower())) for x in L): continue
    P.setdefault(p,[]).append((datetime.fromisoformat(q['ecg_time']),int(q['study_id']),'s' if 's' in c else 'd' if 'd' in c else 'o' if 'o' in c else 'n'))
idx=[];ans=[]
for p in T.patient:
    g=sorted(P.get(int(p),[])); u=[x for x in g if x[2]=='d']; o=[x for x in g if x[2] in 'sn']
    if not u or not o: idx.append(-1); ans.append(-1); continue
    b=min(o,key=lambda x:abs((x[0]-u[0][0]).total_seconds())); idx.append(u[0][1]); ans.append(int(b[2]=='s'))
idx=np.array(idx); ans=np.array(ans); print('same test ECG',(idx==T.study).mean().round(4),'same answer',(ans==T.near).mean().round(4))
from scipy.stats import rankdata
def A_(y,s): r=rankdata(s); n=y.sum(); return round(float((r[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))),3)
s1=np.load('mimic/A1_test.npy'); s2=np.mean([np.load(f'sig/mimic_score{k}.npy')[:,0] for k in range(3)],0); k=ok&(ans>=0); print('AUC own rules: unchanged',A_(ans[k],s1[k]),'US-trained',A_(ans[k],s2[k]))
tr=pd.read_parquet('mimic/train.parquet'); print('patients shared by training and test:',len(set(tr.subject_id)&want),'| studies shared',len(set(tr.study_id)&set(T.study)))
X=np.load('mimic/X.npy',mmap_mode='r'); h={hash(np.asarray(x[1,::7]).tobytes()) for x in X[4000:]}; print('identical signals in training and test:',sum(hash(np.asarray(x[1,::7]).tobytes()) in h for x in X[:4000]))
y=T.near.to_numpy(); g=np.random.default_rng(0); print('answers shuffled:',A_(g.permutation(y[k]),s2[k])); R={}
for n,q in (('within 7 days',T.gap.abs()<=7),('8 days to 1 year',(T.gap.abs()>7)&(T.gap.abs()<=365)),('over 1 year',T.gap.abs()>365),('answer ECG later',T.gap>0),('answer ECG earlier',T.gap<0)): q=q.to_numpy()&ok; R[n]=[A_(y[q],s1[q]),A_(y[q],s2[q]),int(y[q].sum()),int(q.sum())]; print(n,R[n])
json.dump(R,open('results/results_A_time.json','w'))
