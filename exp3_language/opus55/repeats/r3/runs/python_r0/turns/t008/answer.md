```python
import numpy as np
hd=64
def OVh(l,j):
    s=slice(j*hd,(j+1)*hd)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def score(R,OV):
    return np.linalg.norm(R@OV)/(np.linalg.norm(R)*np.linalg.norm(OV))*np.sqrt(384)
readers={}
for l in range(4):
    w1=W[f'ln1_w.{l}']; w2=W[f'ln2_w.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        readers[f'L{l}H{j}q']=(l,W[f'W_q.{l}'][s]*w1)
        readers[f'L{l}H{j}k']=(l,W[f'W_k.{l}'][s]*w1)
        readers[f'L{l}H{j}v']=(l,W[f'W_v.{l}'][s]*w1)
    readers[f'MLP{l}']=(l+0.5,W[f'W_fc.{l}']*w2)
for ja in range(6):
    OV=OVh(0,ja)
    row=[(k,score(R,OV)) for k,(lr,R) in readers.items() if lr>0]
    print('L0H%d ->'%ja, ' '.join(f'{k}:{v:.1f}' for k,v in row))
```