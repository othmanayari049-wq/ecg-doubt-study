"""Protocol 2 B: hospital-diagnosed infarction, PTB database"""
import pyarrow.parquet as pq, numpy as np, json
from scipy.signal import resample_poly, butter, sosfiltfilt
from use_network import score
from stats import boot
f=pq.ParquetFile('sig/ptb.parquet'); sos=butter(2,.5,'high',fs=100,output='sos'); X=[];M=[]
for b in f.iter_batches(16,columns=['record','signal','adc_gain','baseline','fs','age_text','sex','dx_names','n_samples']):
    for r in b.to_pylist():
        v=np.array([l[:10000] for l in r['signal']],np.float32); v=(v-np.array(r['baseline'])[:,None])/np.array(r['adc_gain'])[:,None]; assert r['fs']==1000 and v.shape==(12,10000)
        X.append(sosfiltfilt(sos,resample_poly(v-v.mean(1,keepdims=True),1,10,axis=1),axis=1)); M.append((r['record'],r['age_text'],r['sex'],tuple(r['dx_names'])))
X=np.array(X,np.float32); s=score(X).mean(0); np.save('sig/ptb_X.npy',X); c=np.cumsum([0]+[M[i][1:3]!=M[i-1][1:3] for i in range(1,len(M))])
mi=np.array(['myocardial infarction' in m[3] for m in M]); hc=np.array([m[3]==('sinus rhythm',) for m in M]); ot=~mi&~hc
out={'n':len(M),'infarct':[int(mi.sum()),len(set(c[mi]))],'healthy':[int(hc.sum()),len(set(c[hc]))],'other':[int(ot.sum()),len(set(c[ot]))]}
for n,q in(('vs healthy',hc),('vs other heart disease',ot)): k=mi|q; out[n]=boot(mi[k],s[k],c[k])
k=mi|ot|hc; out['vs all others']=boot(mi,s,c); np.savez('sig/ptb_scores.npz',s=s,mi=mi,hc=hc,c=c); json.dump(out,open('results/results_B_ptb.json','w'),indent=1); print(json.dumps(out,indent=1))
