"""Independent sample around the light-input transition, with termination flags."""
from pathlib import Path
import json
import numpy as np
import sys
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.turn_metrics import _measure, HZ
from eval_turn import rollout

raw_step = ManagerBasedRlEnv.step
flags = []
model = Path(sys.argv[1])
surface = sys.argv[2]
dest=Path(sys.argv[3])
seed, trials = 97041, 128
def logged_step(self,action):
    result=raw_step(self, action)
    stop=(result[2]|result[3]).cpu().numpy()
    for i in np.flatnonzero(stop):
        tm=self.termination_manager
        flags.append((int(i),[k for k in tm.active_terms if tm.get_term(k)[i].item()]))
    return result
ManagerBasedRlEnv.step = logged_step
axis=np.repeat([i*s for i in (20,25,30,35,40) for s in (1,-1)],trials)
targets=np.zeros((300,len(axis)))
targets[50:250]=(1-.8**np.arange(1,201))[:,None]*(axis*0.015)
q,d=rollout(model,targets,seed,surface=surface)
valid,xy,yaw,tilt=_measure(q,d)
angle=np.degrees(yaw-yaw[50])*np.sign(axis)[None,:]
report=dict(seed=seed,surface=surface,model=model.name,size=trials,events=[],stats=[])
for (step,i),(world,terms) in zip(np.argwhere(d),flags,strict=True):
    assert i==world
    report["events"].append(dict(world=world,axis_pct=int(axis[i]),step=int(step),
      seconds_from_stick=round((int(step)+1-HZ)/HZ,2),terms=terms,
      last_5_tilt_deg=tilt[step-4:step+1,i].round(2).tolist()))
for percent in np.unique(axis):
    ids=valid & (axis==percent)
    a=angle[-1,ids]
    report["stats"].append(dict(axis_pct=int(percent),completed=int(ids.sum()),
         retained_deg=np.percentile(a,[10,50,90]).round(2).tolist(),
         before_release_deg=round(float(np.median(angle[250,ids])),2),
         retained_lt10deg=int((a<10).sum()),
         peak_tilt_deg_p90=round(float(np.percentile(tilt[:,ids].max(0),90)),2)))
stem=dest/f"{model.stem}.{surface}.stick{seed}"
Path(str(stem)+'.json').write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
np.savez_compressed(str(stem)+".npz",axis=axis,valid=valid,done=d,yaw_deg=angle,tilt_deg=tilt)
print("SAMPLE", report)
