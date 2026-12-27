"""Main network on certain ECGs of fold 10, both cut-offs there, and the machine-read subgroup sizes."""
import json, numpy as np
from cohort import load, settled
from stats import boot
d,_,_=load(); r=settled(d); s=np.mean([np.load(f'sig/score{k}.npy') for k in range(5)],0); y=(d.state=='MI').to_numpy(); k=~d.patient_id.isin(r.patient).to_numpy()&d.state.isin(['MI','none']).to_numpy()&(d.strat_fold==10).to_numpy()
lo,hi=json.load(open('results/results_2.json'))['F']['thresholds (score)']; json.dump({'auc':boot(y[k].astype(int),s[k],d.patient_id.to_numpy()[k]),'sens_low':float((s[k&y]>=lo).mean()),'spec_high':float((s[k&~y]<hi).mean())},open('results/results_ordinary.json','w'),indent=1)
m=~d.loc[r.ecg].validated_by_human.to_numpy(bool); o=~d.loc[r.other].validated_by_human.to_numpy(bool); json.dump({'n':int((m&o).sum()),'y':int(r.y.to_numpy()[m&o].sum()),'index':int(m.sum())},open('results/results_machine_n.json','w'))
