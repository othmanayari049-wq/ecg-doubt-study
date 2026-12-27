import pyarrow.parquet as pq, numpy as np, pandas as pd, hashlib, subprocess, time
d=pd.read_csv('data/ptbxl_database.csv',index_col='ecg_id'); sums=dict(l.split()[::-1] for l in open('data/SHA256SUMS.txt')); ok=n=0
for k,rg in ((0,0),(1,3),(2,5),(3,2),(4,1)):
    f=pq.ParquetFile(f'sig/train-0000{k}-of-00005.parquet'); t=f.read_row_group(min(rg,f.num_row_groups-1),columns=['record','signal']).slice(7,2).to_pylist()
    for r in t:
        e=int(r['record'][2:]); 
        if e not in d.index: continue
        for a in range(5):
            raw=subprocess.run(['curl','-sfL','-m','60','https://huggingface.co/datasets/roisincrtai/ptb-xl-1.0.3/resolve/main/'+d.filename_hr[e]+'.dat'],capture_output=True).stdout
            if raw: break
            time.sleep(60)
        if not raw: print('no answer',e); continue
        n+=1; ok+=hashlib.sha256(raw).hexdigest()==sums[d.filename_hr[e]+'.dat'] and np.array_equal(np.frombuffer(raw,'<i2').reshape(-1,12).T,np.array(r['signal'])); time.sleep(3)
print('identical to official file with matching checksum:',ok,'of',n)
X=np.load('sig/X.npy',mmap_mode='r'); s=X[::7].std(2); print('flat leads in 1/7 sample',(s<1e-4).sum(),'of',s.size,'nan',np.isnan(X[::7]).sum())
