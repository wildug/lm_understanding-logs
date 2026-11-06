<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
def comp(a_l,a_j,b_l,b_j,which):
    Wo=hm(a_l,a_j)[3]@hm(a_l,a_j)[2]   # OV of source (384x384)
    T=hm(b_l,b_j)[which]
    return np.linalg.norm(T@Wo)/(np.linalg.norm(T)*np.linalg.norm(Wo)/np.sqrt(d))
names=['Q','K','V']
for a_l in range(3):
    for b_l in range(a_l+1,4):
        for w in range(3):
            print(f"src L{a_l} -> tgt L{b_l}  {names[w]}-comp (rows src head, cols tgt head)")
            M=np.array([[comp(a_l,a,b_l,b,w) for b in range(H)] for a in range(H)])
            print(M)
```