"""Compare gentle stick inputs using the controller's 50 Hz yaw smoothing.
Run from software/training with PYTHONPATH=src:scripts on the eval machine.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from eval_turn import rollout
from mjlab_microduck.turn_metrics import _measure, HZ

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("surface", choices=["floor","mat"])
p.add_argument("dest", type=Path)
args = p.parse_args()
seed, size, start = 97037, 32, HZ
# Normalized axis after mapping. Travel before dead zone = 0.10 + 0.90 * abs(axis).
# Use independent worlds for holds and taps, same randomization for both models.
conditions = [(n, sign * i) for n in (20, 200) for i in range(5,51,5) for sign in (1,-1)]
axis = np.repeat([i for n, i in conditions],size) / 100
length = np.repeat([n for n, i in conditions],size)
targets = np.zeros((start+200+HZ,len(axis)))
for t in range(200):
    targets[start+t] = np.where(length>t, 1.5*axis*(1-.8**(t+1)), 0.)
q,done = rollout(args.model,targets,seed,surface=args.surface)
valid,xy,yaw,tilt = _measure(q,done)
# Only use data through the first second after release, the flat_turn window.
heading = np.degrees(yaw-yaw[start]) * np.sign(axis)[None,:]
out = dict(model=args.model.name,sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
           surface=args.surface,seed=seed,size=size,hz=HZ,alpha=.2,deadzone=.1,rows=[])
end_ok=np.zeros(len(axis),bool)
for n,i in conditions:
    begin = start+n
    end = begin+HZ
    group = (axis==i/100) & (length==n)
    assert group.sum()==size
    ok = group & ~done[:end].any(0) & np.isfinite(q[:end+1]).all((0,2))
    end_ok |= ok
    assert ok.sum()>0
    angle = heading[begin,ok]
    after = heading[end,ok]
    cmd = 1.5*abs(i)/100
    speed = np.deg2rad(angle)/(n/HZ)
    stable = np.deg2rad(heading[begin,ok]-heading[begin-100,ok])/2 if n==200 else None
    def quant(a):
        return [round(float(x),4) for x in np.percentile(a,[10,50,90])]
    row = dict(axis_pct=i,travel_pct=round(10+.9*abs(i),2),direction="left" if i>0 else "right",
               command=round(cmd,4),duration=n/HZ,completed=int(ok.sum()),
               commanded_deg=round(float(np.degrees(abs(targets[:,ok][:,0]).sum()/HZ)),3),
               deg_at_release=quant(angle),deg_after_1s=quant(after),
               speed=quant(speed),tail_speed=quant(stable) if n==200 else None,
               at_least_half_speed=int(np.sum(speed>=.5*cmd)),
               at_least_3deg_after_1s=int(np.sum(after>=3)),
               wrong_by_3deg_after_1s=int(np.sum(after<=-3)),
               release_peak_deg=quant(abs(heading[begin:end+1,ok]-angle).max(0)))
    out["rows"].append(row)
    print(i,n,ok.sum(),row["speed"],row["deg_after_1s"],row["at_least_half_speed"])
stem = args.dest/f"{args.model.stem}.{args.surface}.stick97037"
np.savez_compressed(str(stem)+".npz",axis=axis,length=length,yaw_deg=heading,valid=end_ok,done=done)
Path(str(stem)+".json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(stem,end_ok.sum(),"/",len(axis))
