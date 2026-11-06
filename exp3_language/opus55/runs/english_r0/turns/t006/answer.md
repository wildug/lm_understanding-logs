```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
outs={};ins={}
for h in range(6):
    U,S,Vt=np.linalg.svd(OV(0,h))
    outs[h]=U[:,:3];ins[h]=Vt[:3].T
for a in [0,1,4,5,2,3]:
    print(a,[np.round(np.abs(outs[a].T@outs[b]).max(),2) for b in [0,1,4,5,2,3]],[np.round(np.abs(ins[a].T@ins[b]).max(),2) for b in [0,1,4,5,2,3]])
# top1 vectors details
for a in [0,1,4,5]:
    print(a,'out top1 vs others top1',[round(float(outs[a][:,0]@outs[b][:,0]),2) for b in [0,1,4,5]],'in',[round(float(ins[a][:,0]@ins[b][:,0]),2) for b in [0,1,4,5]])
# input direction relation to ln1_w.0
w=W['ln1_w.0']
for a in [0,1,4,5]:
    v=ins[a][:,0]; idx=np.argsort(-np.abs(v))[:8]
    print(a,'in top dims',idx, np.round(v[idx],2), 'w',np.round(w[idx],2))
```