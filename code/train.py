import numpy as np, pandas as pd, torch, time, sys, json
from sklearn.metrics import roc_auc_score
from cohort import load, settled
from model import Net
seed=int(sys.argv[1]); EP=int(sys.argv[2]); torch.set_num_threads(2); torch.manual_seed(seed); rng=np.random.default_rng(seed)
d,_,_=load(); r=settled(d); X=torch.from_numpy(np.load('sig/X.npy')).clamp_(-5,5); y=(d.state=='MI').to_numpy().astype(np.float32); Y=torch.from_numpy(y)
out=~d.patient_id.isin(r.patient).to_numpy(); cert=d.state.isin(['MI','none']).to_numpy(); f=d.strat_fold.to_numpy()
tr,va,te=[np.where(out&cert&m)[0] for m in (f<=8,f==9,f==10)]
P=[set(d.patient_id.iloc[i]) for i in (tr,va,te)]; assert not(P[0]&P[1] or P[0]&P[2] or P[1]&P[2] or (P[0]|P[1]|P[2])&set(r.patient))
if seed==0: print('train/val/test',len(tr),len(va),len(te),'infarct share',y[tr].mean().round(3),y[va].mean().round(3),y[te].mean().round(3),flush=True)
sd=X[tr].std().item(); net=Net(); print('parameters',sum(p.numel() for p in net.parameters())) if seed==0 else 0
opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.01); BS=64; S=EP*(len(tr)//BS); sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=S,pct_start=.25)
def score(i):
    net.eval()
    with torch.no_grad(): return torch.cat([net(X[i[k:k+256]]/sd) for k in range(0,len(i),256)]).numpy()
best=(0,None); log=[]
for e in range(EP):
    net.train(); q=rng.permutation(tr); L=0; t=time.time()
    for k in range(0,len(q)//BS*BS,BS):
        b=q[k:k+BS]; x=X[b]/sd; x=torch.roll(x,int(rng.integers(0,1000)),2)*torch.from_numpy(rng.uniform(.9,1.1,(BS,1,1)).astype(np.float32))+.02*torch.randn_like(x)
        l=nn_l=torch.nn.functional.binary_cross_entropy_with_logits(net(x),Y[b]); opt.zero_grad(); l.backward(); opt.step(); sch.step(); L+=l.item()
    a=roc_auc_score(y[va],score(va)); log.append(a); print(f'seed {seed} epoch {e} loss {L/(len(q)//BS):.3f} val AUC {a:.4f} {time.time()-t:.0f}s',flush=True)
    if a>best[0]: best=(a,{k:v.clone() for k,v in net.state_dict().items()})
net.load_state_dict(best[1]); torch.save(best[1],f'sig/net{seed}.pt'); np.save(f'sig/score{seed}.npy',score(np.arange(len(d))))
json.dump(dict(seed=seed,val=log,best=best[0],test=float(roc_auc_score(y[te],np.load(f'sig/score{seed}.npy')[te]))),open(f'sig/log{seed}.json','w')); print('seed',seed,'fold-10 AUC',json.load(open(f'sig/log{seed}.json'))['test'],flush=True)
