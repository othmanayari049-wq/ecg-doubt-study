"""Average heartbeats and the heartbeat map (which part of the beat in which lead moves the score). Descriptive, added for the paper."""
import json, time, numpy as np, pandas as pd, torch
from scipy.signal import find_peaks, butter, sosfiltfilt
from cohort import load, settled
from model import Net
torch.set_num_threads(2); d,_,_=load(); r=settled(d); pos={e:i for i,e in enumerate(d.index)}; XX=np.load('sig/X.npy',mmap_mode='r'); y=r.y.to_numpy(); sc=d.scp.loc[r.ecg]
has=lambda K:sc.map(lambda q:any(k in K for k in q)).to_numpy(); inf=has(('IMI','ILMI','IPLMI','IPMI')); ant=has(('ASMI','AMI','ALMI','LMI')); G={'inferior':inf&~ant,'anterior':ant&~inf}
sos=butter(2,[8,25],'band',fs=100,output='sos')
def peaks(x):
    e=np.sqrt((sosfiltfilt(sos,x,axis=1)**2).mean(0)); e=np.convolve(e,np.ones(7)/7,'same'); p,_=find_peaks(e,distance=35,height=.35*np.quantile(e,.98)); return p
PRE,POST=30,50
def beat(x):
    p=[q for q in peaks(x) if q>=PRE+3 and q+POST+3<1000]
    if len(p)<3: return None,p
    t=np.median([x[:,q-PRE:q+POST] for q in p],0); out=[]; w=slice(PRE-10,PRE+12); a=[]
    for q in p:  # align to the median beat
        b=max(range(-3,4),key=lambda k:(x[:,q+k-PRE:q+k+POST][:,w]*t[:,w]).sum()); out.append(x[:,q+b-PRE:q+b+POST]); a.append(q+b)
    m=np.median(out,0); return m-np.median(m[:,PRE-12:PRE-7],1,keepdims=True),a
def bank(ix):
    B=np.full((len(ix),12,PRE+POST),np.nan,np.float32); P=[]
    for j,i in enumerate(ix): b,p=beat(np.array(XX[i])); P.append(p); B[j]=b if b is not None else np.nan
    return B,P
I=np.array([pos[e] for e in r.ecg]); B,P=bank(I); hr=np.array([len(p)*6 for p in P]); print('beats found per ECG',np.percentile(hr/6,[0,5,50,95,100]),'without beats',np.isnan(B[:,0,0]).sum())
def summ(b): b=b[~np.isnan(b[:,0,0])]; g=np.random.default_rng(0); m=b.mean(0); q=np.array([b[g.integers(0,len(b),len(b))].mean(0) for _ in range(500)]); lo,hi=np.percentile(q,[2.5,97.5],axis=0); return dict(n=len(b),mean=m.round(4).tolist(),lo=lo.round(4).tolist(),hi=hi.round(4).tolist())
O={g:{('no','yes')[v]:summ(B[k&(y==v)]) for v in(0,1)} for g,k in G.items()}
out=~d.patient_id.isin(r.patient).to_numpy()&(d.strat_fold<=8).to_numpy(); g=np.random.default_rng(0); no=g.choice(np.where(out&(d.state=='none').to_numpy())[0],1500,replace=False); O['certain no']=summ(bank(no)[0])
IN,AN={'IMI','ILMI','IPLMI','IPMI'},{'ASMI','AMI','ALMI','LMI'}; S=d.scp.map(lambda q:{k for k,v in q.items() if v==100})
for n,A,C in(('inferior',IN,AN),('anterior',AN,IN)): k=out&(d.state=='MI').to_numpy()&S.map(lambda q:bool(q&A)).to_numpy()&~d.scp.map(lambda q:bool(set(q)&C)).to_numpy(); O['certain '+n]=summ(bank(np.where(k)[0])[0]); print(n,O['certain '+n]['n'])
json.dump(O,open('results/results_beats.json','w')); print({g:{v:O[g][v]['n'] for v in O[g]} for g in G})
SD=json.load(open('networks/scale.json'))['sd']; N=[]
for k in range(5): m=Net(); m.load_state_dict(torch.load(f'networks/net{k}.pt')); N.append(m.eval())
def score(Z):
    with torch.no_grad(): return sum(m(Z) for m in N).numpy()/5
W=4; ed=np.arange(-24,40,W); H=np.zeros((len(I),12,len(ed)),np.float32); base=np.zeros(len(I)); t0=time.time()  # 40 ms windows, 240 ms before to 400 ms after the R peak
for j,i in enumerate(I):
    x=np.clip(np.array(XX[i]),-5,5); Z=[x]
    for l in range(12):
        for a in ed:
            z=x.copy()
            for q in P[j]:
                u,v=q+a,q+a+W
                if u>=1 and v<999: z[l,u:v]=np.interp(np.arange(u,v),[u-1,v],[x[l,u-1],x[l,v]])
            Z.append(z)
    s=score(torch.from_numpy(np.array(Z,np.float32)/SD)); base[j]=s[0]; H[j]=(s[0]-s[1:]).reshape(12,-1)
    if j%50==0: print(j,round(time.time()-t0),'s',flush=True)
np.save('sig/heat.npy',H); chk=np.mean([np.load(f'sig/score{k}.npy') for k in range(5)],0)[I]; print('scores reproduced, largest difference',abs(base-chk).max())
json.dump({'edges ms':(ed*10).tolist(),'width ms':W*10,'groups':{g:{v:{'n':int((k&(y==q)).sum()),'map':H[k&(y==q)].mean(0).round(4).tolist()} for q,v in((1,'yes'),(0,'no'))} for g,k in G.items()}},open('results/results_heat.json','w'))
