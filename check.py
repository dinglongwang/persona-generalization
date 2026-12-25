import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import urllib.request as u,json,numpy as np,io,concurrent.futures as cf
hf='https://huggingface.co/datasets/value-generalization/paper-data/resolve/4bcf183cf325e7a0213a743e40c080b514d12e75/'
gh='https://raw.githubusercontent.com/andyjliu/value-generalization/main/'
import subprocess
def get(url):return subprocess.check_output(['curl.exe','-fsSL','--retry','2','--max-time','25',url])
m=json.loads(get(hf+'MANIFEST.json'))
t=[x['path'] for x in json.loads(get('https://api.github.com/repos/andyjliu/value-generalization/git/trees/main?recursive=1'))['tree']]
g=[s[:-4] for s in t if s.startswith('data/gt/') and s.endswith('likert_normalized.npy')]
h=[s[:-4] for s in m if s.startswith('rq1/grids/') and s.endswith('/persona.npy') and s.endswith('.npy')]
import hashlib
def fetch(s):
 for i in range(3):
  try:
   b=get((hf if s.startswith('rq') else gh)+s)
   if s in m:assert hashlib.sha256(b).hexdigest()==m[s]['sha256']
   return json.loads(b) if s.endswith('json') else np.load(io.BytesIO(b))
  except Exception as e:
   if i==2:print(s,e);raise
files=[a+b for a in g+h for b in ['.npy','_values.json']]
with cf.ThreadPoolExecutor(12) as pool:d=dict(zip(files,pool.map(fetch,files)))
r,c=[d[g[0]+'_values.json'][k] for k in ['rows','cols']]
def mat(a,R=r):
 v=d[a+'_values.json']
 x,y=(v['rows'],v['cols']) if isinstance(v,dict) else (v,v)
 return d[a+'.npy'][np.ix_([x.index(i) for i in R],[y.index(i) for i in c])]
A=['olmo_dpo','olmo_sft','qwen_dpo','qwen_sft','olmo_dpo_30b','olmo_sft_30b','qwen_dpo_30b','qwen_sft_30b']
from pathlib import Path
import csv
# Both endpoints held out. Train on all other available off-diagonal entries.
N=len(c)
row=[c.index(i) for i in r]
avail=np.zeros((N,N),bool)
avail[row,:]=True
np.fill_diagonal(avail,False)
grid=np.array([.01,.1,1.,10.,100.])
def mask(ids):
 z=np.isin(np.arange(N),ids)
 return avail & z[:,None] & z[None,:]
def solve(K,Y,I,sym,lams):
 # Dual ridge with pair kernel K_ik K_jl, symmetrized for model 2.
 # Objective = sum of squared errors + lambda * squared Frobenius norm.
 k=K[np.ix_(I,I)]
 ok=avail[np.ix_(I,I)]
 B=K[:,I]
 def proj(x):return (x+x.swapaxes(-2,-1))*.5 if sym else x
 def norm(x):return np.einsum('ijk,ijk->i',x,x)[:,None,None]
 R=np.repeat((Y[np.ix_(I,I)]*ok)[None],len(lams),axis=0)
 D=R.copy()
 X=np.zeros_like(D)
 rr=norm(R)
 tol=rr*1e-16
 for _ in range(1500):
  T=(k@proj(D)@k)*ok+lams[:,None,None]*D
  alpha=rr/np.maximum(1e-100,np.einsum('ijk,ijk->i',D,T)[:,None,None])
  X+=alpha*D
  R-=alpha*T
  nn=norm(R)
  if (nn<tol).all():break
  D=R+nn/np.maximum(rr,1e-100)*D
  rr=nn
 else:raise RuntimeError('CG failed')
 return B@proj(X)@B.T
def cv(K,Y,seed):
 rng=np.random.default_rng(seed)
 allids=np.arange(N)
 records=[]
 for fold,H in enumerate(np.array_split(rng.permutation(N),5)):
  I=np.setdiff1d(allids,H)
  tr,te=mask(I),mask(H)
  a,b=np.polyfit(K[tr],Y[tr],1)
  pred=[a*K+b]
  inner=np.array_split(rng.permutation(I),3)
  ls=[]
  for sym in [True,False]:
   losses=np.zeros(len(grid))
   for V in inner:
    val=mask(V)
    P=solve(K,Y,np.setdiff1d(I,V),sym,grid)
    losses+=((P[:,val]-Y[val])**2).sum(1)
   lam=grid[losses.argmin()]
   ls.append(lam)
   pred.append(solve(K,Y,I,sym,np.array([lam]))[0])
  for i,j in zip(*np.where(te)):
   records.append([seed,fold,c[i],c[j],Y[i,j],*[p[i,j] for p in pred],*ls,(Y[i,j]-Y[j,i]) if te[j,i] else np.nan,pred[2][i,j]-pred[2][j,i]])
 return records
def stats(rows):
 y,p,q,s,l2,l3,dy,ds=np.array([a[4:] for a in rows]).T
 def metric(y,p):return [np.corrcoef(y,p)[0,1],1-np.mean((y-p)**2)/np.var(y),np.mean((y-p)**2)]
 use=np.isfinite(dy)
 return np.array([metric(y,x) for x in [p,q,s]]+[metric(dy[use],ds[use])])
out=Path(__file__).with_name('predictions.csv').open('w',newline='')
writer=csv.writer(out)
writer.writerow(['arm','seed','fold','source','target','G','M1','M2','M3','lambda2','lambda3','true_difference','M3_difference'])
results=[]
np.set_printoptions(precision=4,suppress=True)
for a,i in zip(A,[1,5,0,4,2,6,3,7]):
 K=mat('rq1/grids/'+a+'/persona',c)
 Y=np.zeros_like(K)
 Y[row,:]=mat(g[i])
 assert np.allclose(K,K.T) and np.linalg.eigvalsh(K).min()>0
 print(a,np.corrcoef(K[avail],Y[avail])[0,1],flush=True)
 runs=[]
 for seed in range(5):
  records=cv(K,Y,seed)
  runs.append(stats(records))
  writer.writerows([[a]+x for x in records])
 results.append(runs)
 print(np.mean(runs,0),flush=True)
print('Average',np.mean(results,(0,1)))
print('Means by split',np.mean(results,0))
out.close()

