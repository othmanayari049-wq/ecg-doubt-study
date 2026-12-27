import torch, torch.nn as nn
class B(nn.Module):
    def __init__(s,i,o,st):
        super().__init__(); s.a=nn.Conv1d(i,o,7,st,3,bias=False); s.b=nn.BatchNorm1d(o); s.c=nn.Conv1d(o,o,7,1,3,bias=False); s.d=nn.BatchNorm1d(o)
        s.k=nn.Identity() if i==o and st==1 else nn.Sequential(nn.AvgPool1d(st,ceil_mode=True) if st>1 else nn.Identity(),nn.Conv1d(i,o,1,bias=False),nn.BatchNorm1d(o))
    def forward(s,x): return torch.relu(s.d(s.c(torch.relu(s.b(s.a(x)))))+s.k(x))
class Net(nn.Module):
    def __init__(s,w=(32,48,64,96)):
        super().__init__(); s.stem=nn.Sequential(nn.Conv1d(12,w[0],11,2,5,bias=False),nn.BatchNorm1d(w[0]),nn.ReLU(),nn.MaxPool1d(2))
        L=[]; i=w[0]
        for j,o in enumerate(w): L+=[B(i,o,1 if j==0 else 2),B(o,o,1)]; i=o
        s.body=nn.Sequential(*L); s.drop=nn.Dropout(.3); s.out=nn.Linear(2*i,1)
    def forward(s,x):
        h=s.body(s.stem(x)); return s.out(s.drop(torch.cat([h.mean(2),h.amax(2)],1)))[:,0]
