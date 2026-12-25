import csv,numpy as np
from collections import defaultdict
from pathlib import Path
groups=defaultdict(list)
with Path(__file__).with_name('predictions.csv').open() as f:
 for a in list(csv.reader(f))[1:]:
  groups[tuple(a[:3])].append(a)
runs=defaultdict(list)
for (arm,seed,fold),rows in groups.items():
 x=np.array([a[5:9] for a in rows],float)
 i,j=np.array([a[3:5] for a in rows]).T
 design=np.column_stack([z[:,None]==np.unique(z) for z in (i,j)])
 res=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
 diff=np.array([a[-2:] for a in rows],float)
 ok=np.isfinite(diff[:,0])
 Z=design[ok,:len(np.unique(i))].astype(float)-(j[ok,None]==np.unique(i))
 delta=diff[ok]
 rem=delta-Z@np.linalg.lstsq(Z,delta,rcond=None)[0]
 runs[arm,seed].append((x,res,delta,rem))
def report(folds):
 x,res,delta,rem=[np.vstack(z) for z in zip(*folds)]
 def scores(x):
  y=x[:,0]
  return [np.corrcoef(y,p)[0,1] for p in x.T[1:]]+[1-np.sum((p-y)**2)/np.sum((y-y.mean())**2) for p in x.T[1:]]
 return np.array(scores(x)+scores(res)+scores(delta)+scores(rem)+[1-np.sum(rem[:,0]**2)/np.sum(delta[:,0]**2)])
np.set_printoptions(precision=4,suppress=True)
s=np.array([report(z) for z in runs.values()]).reshape(-1,5,17)
print('arms',s.mean(1))
print('mean',s.mean((0,1)))
print('minimum gain R2',np.diff(s[:,:,3:6],axis=2).min((0,1)))
print('mean by seed',s.mean(0)[:,:6])

