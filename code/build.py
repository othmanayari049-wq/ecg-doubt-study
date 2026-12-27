import pyarrow.parquet as pq, numpy as np, pandas as pd, glob, hashlib, urllib.request, gc
from scipy.signal import resample_poly, butter, sosfiltfilt
d=pd.read_csv('data/ptbxl_database.csv',index_col='ecg_id'); pos={e:i for i,e in enumerate(d.index)}
X=np.zeros((len(d),12,1000),np.float32); got=np.zeros(len(d),bool); sos=butter(2,.5,'high',fs=100,output='sos'); odd=[]

for f in sorted(glob.glob('sig/train-*.parquet')):
    p=pq.ParquetFile(f)
    for b in p.iter_batches(256,columns=['record','signal','lead_names','adc_gain','fs']):
        c=b.column('signal'); v=c.flatten().flatten().to_numpy(); rec=b.column('record').to_pylist(); ln=b.column('lead_names').to_pylist(); ag=b.column('adc_gain').to_pylist(); fs=b.column('fs').to_pylist()
        assert len(v)==len(rec)*60000; v=v.reshape(len(rec),12,5000)
        for k,r in enumerate(rec):
            e=int(r[2:])
            if e not in pos: odd.append(e); continue
            assert ln[k]==['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'] and set(ag[k])=={1000.0} and fs[k]==500
            X[pos[e]]=sosfiltfilt(sos,resample_poly(v[k].astype(np.float32)/1000,1,5,axis=1),axis=1); got[pos[e]]=True
    print(f,got.sum(),flush=True)
print('missing',(~got).sum(),'not in v1.0.3',len(odd)); np.save('sig/X.npy',X); np.save('sig/got.npy',got)
print('flat leads',(X.std(2)<1e-4).sum(),'nan',np.isnan(X).sum())
