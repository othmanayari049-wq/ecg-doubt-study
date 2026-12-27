"""Score ECGs with the five saved networks. Input: n x 12 x 1000, millivolts, 100 Hz, 0.5 Hz high-pass (see build.py)."""
import json, numpy as np, torch
from model import Net
SD=json.load(open('networks/scale.json'))['sd']
def score(x):
    x=torch.from_numpy(np.array(x,np.float32)).clamp(-5,5); out=[]
    for k in range(5):
        n=Net(); n.load_state_dict(torch.load(f'networks/net{k}.pt')); n.eval()
        with torch.no_grad(): out.append(torch.cat([n(b/SD) for b in x.split(256)]).numpy())
    return np.array(out)
