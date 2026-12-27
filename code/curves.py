"""For the training figure. Trains the main network again with the same design and records, after every epoch, the loss and AUC on
certain ECGs (fold 9) and the AUC on the 414 doubtful ECGs. Nothing is chosen with the doubtful ECGs. python3 curves.py SHARE SEED"""
import sys, json, time, numpy as np, torch
from sklearn.metrics import roc_auc_score as auc
from cohort import load, settled
from model import Net
share,seed=float(sys.argv[1]),int(sys.argv[2]); torch.set_num_threads(2); torch.manual_seed(seed); rng=np.random.default_rng(seed)
d,_,_=load(); r=settled(d); y=(d.state=='MI').to_numpy().astype(np.float32); out=~d.patient_id.isin(r.patient).to_numpy(); cert=d.state.isin(['MI','none']).to_numpy(); f=d.strat_fold.to_numpy()
tr,va,te=[np.where(out&cert&m)[0] for m in(f<=8,f==9,f==10)]; ix={e:i for i,e in enumerate(d.index)}; do=np.array([ix[e] for e in r.ecg]); yd=r.y.to_numpy()
if share<1: p=d.patient_id.to_numpy()[tr]; u=np.random.default_rng(100+seed).permutation(np.unique(p)); tr=tr[np.isin(p,u[:int(len(u)*share)])]
X=np.load('sig/X.npy',mmap_mode='r'); g=lambda i:torch.from_numpy(np.array(X[i])).clamp_(-5,5)
A,V,T,D=g(tr),g(va),g(te),g(do); Y=torch.from_numpy(y[tr]); sd=A.std().item(); net=Net(); BS=64; n=len(tr)//BS; EP=12 if share==1 else round(1386/n); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.01); sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=EP*n,pct_start=.25); bce=torch.nn.functional.binary_cross_entropy_with_logits
def sc(Z):
    net.eval()
    with torch.no_grad(): return torch.cat([net(Z[k:k+256]/sd) for k in range(0,len(Z),256)])
L=[]; best=0
for e in range(EP):
    net.train(); q=rng.permutation(len(tr)); l0=0; t=time.time()
    for k in range(0,n*BS,BS):
        b=q[k:k+BS]; x=torch.roll(A[b]/sd,int(rng.integers(0,1000)),2)*torch.from_numpy(rng.uniform(.9,1.1,(BS,1,1)).astype(np.float32)); x=x+.02*torch.randn_like(x)
        l=bce(net(x),Y[b]); opt.zero_grad(); l.backward(); opt.step(); sch.step(); l0+=l.item()
    if share==1 or e%max(1,EP//12)==0 or e==EP-1:
        v=sc(V); a=float(auc(y[va],v)); s=sc(D).numpy(); L.append(dict(epoch=e+1,train=l0/n,val=bce(v,torch.from_numpy(y[va])).item(),auc=a,doubt=float(auc(yd,s)),lr=sch.get_last_lr()[0])); print(share,seed,L[-1],round(time.time()-t),'s',flush=True)
        if a>best: best=a; bs=(s,sc(T).numpy())
json.dump(dict(n=len(tr),mi=int(y[tr].sum()),log=L,test=float(auc(y[te],bs[1])),doubt=float(auc(yd,bs[0]))),open(f'curves/{share:g}_{seed}.json','w')); np.save(f'curves/{share:g}_{seed}_doubt.npy',bs[0]); np.save(f'curves/{share:g}_{seed}_test.npy',bs[1])
