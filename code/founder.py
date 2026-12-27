"""Protocol 2 E: ECGFounder outputs and features. python3 founder.py bench|run"""
import sys, time, os, numpy as np, torch, glob, pyarrow.parquet as pq, pandas as pd
sys.path.insert(0,os.environ.get('ECGFOUNDER','ECGFounder')); from net1d import Net1D
from cohort import load, settled
torch.set_num_threads(2); m=Net1D(in_channels=12,base_filters=64,ratio=1,filter_list=[64,160,160,400,400,1024,1024],m_blocks_list=[2,2,2,3,3,4,4],kernel_size=16,stride=2,groups_width=16,verbose=False,use_bn=False,use_do=False,n_classes=150)
torch.serialization.add_safe_globals([np.dtype,(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),type(np.dtype('f8')),type(np.dtype('f4'))])  # plain numbers only
c=torch.load('sig/ecgfounder.pth',map_location='cpu',weights_only=True)
print(m.load_state_dict(c['state_dict'],strict=True)); m.eval(); F=[]; m.dense.register_forward_pre_hook(lambda _,i:F.append(i[0].numpy().copy()))
d,_,_=load(); r=settled(d); out=~d.patient_id.isin(r.patient).to_numpy(); cert=d.state.isin(['MI','none']).to_numpy(); f=d.strat_fold.to_numpy(); g=np.random.default_rng(0); E=d.index.to_numpy()
tr=np.where(out&cert&(f<=8))[0]; mi=(d.state=='MI').to_numpy(); a=tr[mi[tr]]; b=g.choice(tr[~mi[tr]],4000,replace=False); te=np.where(out&cert&(f==10))[0]
want=set(E[a])|set(E[b])|set(E[te])|set(r.ecg); print('to score',len(want),'train infarct',len(a),flush=True)
def raw():
    for p in sorted(glob.glob('sig/train-*.parquet')):
        for t in pq.ParquetFile(p).iter_batches(256,columns=['record','signal']):
            v=t.column('signal').flatten().flatten().to_numpy().reshape(-1,12,5000)
            for i,q in enumerate(t.column('record').to_pylist()):
                if int(q[2:]) in want: yield int(q[2:]),v[i]
I=[];L=[];B=[];t0=time.time(); lim=64 if sys.argv[1]=='bench' else 10**9
def flush():
    x=np.stack(B).astype(np.float32); x=(x-x.mean((1,2),keepdims=True))/(x.std((1,2),keepdims=True)+1e-8)
    with torch.no_grad(): L.append(m(torch.from_numpy(x)).numpy()); B.clear()
for e,v in raw():
    I.append(e); B.append(v.copy())
    if len(B)==32: flush()
    if len(I)%1600==0: print(len(I),round(time.time()-t0),'s',flush=True)
    if len(I)>=lim: break
if B: flush()
print(len(I),'ECGs in',round(time.time()-t0),'s'); np.savez('sig/founder.npz' if lim>1e8 else 'sig/bench.npz',ecg=np.array(I),logit=np.concatenate(L),feat=np.concatenate(F))
