```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
_,S4,V4=np.linalg.svd(hm(0,4)[3]@hm(0,4)[2])
_,S0,V0=np.linalg.svd(hm(0,0)[3]@hm(0,0)[2])
a=V4[:3]; b=V0[:3]
print('overlap L0H4 in-dirs vs L0H0 in-dirs', np.round(np.linalg.svd(a@b.T,compute_uv=False),3))
# Q/K of other heads: gain along these directions relative to average direction
for j in range(6):
    Wq,Wk,Wv,Wo=hm(0,j)
    avgq=np.linalg.norm(Wq)/np.sqrt(384); avgk=np.linalg.norm(Wk)/np.sqrt(384); avgv=np.linalg.norm(Wv)/np.sqrt(384)
    print(f'L0H{j}', 'q',np.round(np.linalg.norm(Wq@a.T,axis=0)/avgq,2),'k',np.round(np.linalg.norm(Wk@a.T,axis=0)/avgk,2),'v',np.round(np.linalg.norm(Wv@a.T,axis=0)/avgv,2))
Wf=W['W_fc.0']*W['ln2_w.0']
print('fc0 gain',np.round(np.linalg.norm(Wf@a.T,axis=0)/(np.linalg.norm(Wf)/np.sqrt(384)),2))
print('ln1_w.0 stats on a dirs: weighted', [float((W['ln1_w.0']*x**2).sum()) for x in a])
# where do a dirs live: top coordinates
for x in a:
    idx=np.argsort(-abs(x))[:10]; print(idx, np.round(x[idx],2))
```