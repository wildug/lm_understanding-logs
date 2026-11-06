```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
readers={
 'L0H3v':(head(0,3)[2],30),'L0H0v':(head(0,0)[2],30),'MLP0':(W['W_fc.0']*W['ln2_w.0'],50),
 'L3H3v':(head(3,3)[2],50),'L3H3q':(head(3,3)[0],50),'L1H1v':(head(1,1)[2],50),'L2H4v':(head(2,4)[2],50),'MLP1':(W['W_fc.1']*W['ln2_w.1'],60)}
Ps={k:rowsp(M,r)@rowsp(M,r).T for k,(M,r) in readers.items()}
S=sum(Ps.values())
ev=np.linalg.eigvalsh(S)[::-1]
print("consensus eig (8 readers):",ev[:40])
# random baseline: expected sum of dims/384
print("random expectation per dim:",sum(r for _,r in readers.values())/384)
S2=Ps['L0H3v']+Ps['L0H0v']+Ps['MLP0']
print("L0-only consensus (3):",np.linalg.eigvalsh(S2)[::-1][:36])
S3=Ps['L3H3v']+Ps['L3H3q']+Ps['MLP0']+Ps['L0H3v']
print("L3H3 v,q + MLP0 + L0H3v:",np.linalg.eigvalsh(S3)[::-1][:36])
```