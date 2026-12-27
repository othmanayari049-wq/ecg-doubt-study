import zipr, numpy as np, pandas as pd, hashlib, sys
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly, butter, sosfiltfilt
from mimic_cohort import load
d=load(); r=pd.read_parquet('mimic/settled.parquet'); g=np.random.default_rng(0)
T=r.iloc[np.sort(g.choice(len(r),4000,replace=False))].reset_index(drop=True); T.to_parquet('mimic/test.parquet')
k=d[~d.bad&d.state.isin(['MI','none'])&~d.subject_id.isin(r.patient)]; k=k.sample(frac=1,random_state=0).drop_duplicates('subject_id')
A=pd.concat([k[k.state=='MI'].head(6000),k[k.state=='none'].head(14000)]).sample(frac=1,random_state=1); A['y']=(A.state=='MI').astype(int); A=A.reset_index()[['index','subject_id','study_id','y','path']]; A.to_parquet('mimic/train.parquet')
P=list(d.loc[T.row].path)+list(A.path); assert len(set(P))==len(P); want={p.split('/',1)[1]+'.dat':i for i,p in enumerate(P)}; E=[None]*len(P); H=[]
for e in zipr.entries(zipr.directory()):
    q=e[0].split('/files/',1)
    if len(q)==2:
        if q[1] in want: E[want[q[1]]]=e
        elif q[1].endswith('.hea') and q[1][:-4]+'.dat' in want and len(H)<150: H.append(e)
print('found',sum(x is not None for x in E),'of',len(P),flush=True)
sh={}; 
for l in open('mimic/SHA256SUMS.txt'):
    a,b=l.split(None,1); b=b.strip().lstrip('*./')
    if b.startswith('files/') and b[6:] in want: sh[b[6:]]=a
hs=[zipr.read(e).decode() for e in H]; lay={(tuple(x.split()[-1] for x in h.splitlines()[1:13]),tuple(x.split()[2] for x in h.splitlines()[1:13]),h.splitlines()[0].split(None,1)[1][:12]) for h in hs}; print('header layouts in 150 files:',lay,flush=True); assert len({l[0] for l in lay})==1
order=[l.upper() for l in list(lay)[0][0]]; ix=[order.index(x) for x in ['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']]
gain=float(list(lay)[0][1][0].split('(')[0].split('/')[0]); X=np.lib.format.open_memmap('mimic/X.npy','w+',np.float32,(len(P),12,1000)); R=np.lib.format.open_memmap('mimic/raw_test.npy','w+',np.int16,(4000,12,5000)); sos=butter(2,.5,'high',fs=100,output='sos'); names=list(want); st=np.zeros(len(P),np.int8)
def one(i):
    try:
        b=zipr.read(E[i]); 
        if hashlib.sha256(b).hexdigest()!=sh.get(names[i]): st[i]=2; return
        v=np.frombuffer(b,'<i2').reshape(-1,12).T[ix]
        if v.shape[1]!=5000: st[i]=3; return
        if (v==-32768).any(): st[i]=4; v=np.where(v==-32768,0,v)
        X[i]=sosfiltfilt(sos,resample_poly(v.astype(np.float32)/gain,1,5,axis=1),axis=1); st[i]=max(st[i],1)
        if i<4000: R[i]=v
    except Exception as x: st[i]=9
with ThreadPoolExecutor(12) as ex:
    for j,_ in enumerate(ex.map(one,range(len(P)))):
        if j%2000==0: print(j,flush=True)
np.save('mimic/status.npy',st); print('status 1 ok, 2 checksum, 3 length, 4 gaps, 9 failed:',dict(zip(*np.unique(st,return_counts=True))),'gain',gain)
