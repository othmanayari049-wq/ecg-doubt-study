"""Score ECGs with the five main networks. No data download is needed for the examples.

    python code/demo.py                 three doubtful ECGs of PTB-XL (Figure 2 of the paper)
    python code/demo.py my_ecg.npy      your own ECG: 12 x 1000 or n x 12 x 1000, in millivolts, 100 Hz, 10 seconds,
                                        leads I II III aVR aVL aVF V1-V6, high-pass filtered at 0.5 Hz

For research only. The score is not a diagnosis."""
import json, sys, numpy as np
from use_network import score
LOW,HIGH=json.load(open('results/results_2.json'))['F']['thresholds (score)']  # cut-offs taken from certain ECGs; they do not carry over to doubtful ones (see README)
if len(sys.argv)>1:
    x=np.load(sys.argv[1]); x=x[None] if x.ndim==2 else x
    if x.ndim!=3 or x.shape[1:]!=(12,1000): sys.exit(f'expected 12 x 1000 or n x 12 x 1000, got {x.shape}')
    if np.abs(x).max()>30: print('Warning: values above 30. Is the signal in millivolts?')
    names=[f'ECG {i+1}' for i in range(len(x))]; truth=['']*len(x)
else:
    z=np.load('examples/three_doubtful_ecgs.npz'); x=z['ecg']; names=[f'PTB-XL {i}' for i in z['ecg_id']]; truth=['infarct','no infarct','no infarct (the network is wrong here)']
s=score(x).mean(0); print(f"{'ECG':14}{'score':>7}   {'position':32}{'read with certainty on another ECG' if truth[0] else ''}")
for n,v,t in zip(names,s,truth): print(f"{n:14}{v:+7.2f}   {'below the low cut-off' if v<LOW else 'above the high cut-off' if v>=HIGH else 'between the cut-offs':32}{t}")
