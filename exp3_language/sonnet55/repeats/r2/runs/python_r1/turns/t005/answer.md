
<invoke name="x">
</invoke>
```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
def OVM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return W[f'W_o.{l}'][:,sl(j)]@(W[f'W_v.{l}'][sl(j)]@D)
def cos(a,b): return (a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)
np.set_printoptions(linewidth=200)
for l in range(4):
    Ms=[QKM(l,j) for j in range(H)];Os=[OVM(l,j) for j in range(H)]
    print("layer",l,"QK cos");print(np.round([[cos(Ms[a],Ms[b]) for b in range(H)] for a in range(H)],2))
    print("layer",l,"OV cos");print(np.round([[cos(Os[a],Os[b]) for b in range(H)] for a in range(H)],2))
```