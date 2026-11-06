```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={j:headmats(0,j) for j in range(6)}
P=topin(np.vstack([hm[1][0],hm[1][1],hm[5][0],hm[5][1]]),16)
E0=topin(np.hstack([topin(hm[1][3]@hm[1][2],20),topin(hm[5][3]@hm[5][2],20)]).T,28)
Eo=E0-P@(P.T@E0); Eo=np.linalg.svd(Eo,full_matrices=False)[0][:,:24]
kv={};qv={}
for j in [0,2,3,1,5]:
    B=hm[j][0].T@hm[j][1]
    blk=P.T@B@Eo
    U,S,Vt=np.linalg.svd(blk)
    kv[j]=Eo@Vt[0]; qv[j]=P@U[:,0]
    # sign: make the q-side aligned with the mean-ish; report
for a in kv:
    print(a,'key-token dir cos with others', {b: round(float(kv[a]@kv[b]),2) for b in kv}, ' q-dir cos', {b: round(float(qv[a]@qv[b]),2) for b in qv})
# relation to OV input of heads 0,3 and 4
for j in [0,3,4]:
    OV=hm[j][3]@hm[j][2]; V=np.linalg.svd(OV)[2][:3]
    print('OV',j,'input dirs vs key-token dirs', {b: np.round(np.abs(V@kv[b]),2).tolist() for b in [0,2,3]})
```