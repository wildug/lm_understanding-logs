```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
OV={}
for j in range(6):
    q,k,v,o=headmats(0,j); OV[j]=o@v
for j in [0,4,3,2]:
    U,S,Vt=np.linalg.svd(OV[j]); print(j,S[:6].round(2))
U4,S4,V4=np.linalg.svd(OV[4]); U0,S0,V0=np.linalg.svd(OV[0])
print('in-dir overlap 4 vs 0', (V4[:3]@V0[:3].T).round(2))
print('out-dir overlap 4 vs 0', (U4[:,:3].T@U0[:,:3]).round(2))
# where do the input directions live (top coords)
for name,V in [('V4_0',V4[0]),('V4_1',V4[1]),('V0_0',V0[0]),('V0_1',V0[1])]:
    idx=np.argsort(-np.abs(V))[:8]; print(name, list(zip(idx.tolist(), V[idx].round(2).tolist())), 'kurt', round(float((V**4).sum()*384),1))
for name,U in [('U4_0',U4[:,0]),('U4_1',U4[:,1]),('U0_0',U0[:,0]),('U0_1',U0[:,1])]:
    idx=np.argsort(-np.abs(U))[:8]; print(name, list(zip(idx.tolist(), U[idx].round(2).tolist())), 'kurt', round(float((U**4).sum()*384),1))
```