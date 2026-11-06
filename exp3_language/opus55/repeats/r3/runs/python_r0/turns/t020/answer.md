```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
np.set_printoptions(linewidth=200, precision=2, suppress=True)
for l in range(4):
    QKs=[];OVs=[]
    for j in range(6):
        Wq,Wk,Wv,Wo=hm(l,j); QKs.append((Wq.T@Wk).ravel()); OVs.append((Wo@Wv).ravel())
    QKs=np.array(QKs); OVs=np.array(OVs)
    QKs/=np.linalg.norm(QKs,axis=1,keepdims=True); OVs/=np.linalg.norm(OVs,axis=1,keepdims=True)
    print('layer',l,'QK cos\n',QKs@QKs.T,'\nOV cos\n',OVs@OVs.T)
```