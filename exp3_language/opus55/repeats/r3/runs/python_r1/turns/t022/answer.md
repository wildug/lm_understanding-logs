```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
OV5=hm[(0,5)][3]@hm[(0,5)][2]
# E: input subspace of OV5 only
U,S,Vt=np.linalg.svd(OV5); print('OV5 sv',S[:34].round(3))
for kE in [20,24,27,28]:
    E=Vt[:kE].T
    Ms={}
    for (l,g) in [(2,1),(3,1),(3,5)]:
        q,k,v,o=hm[(l,g)]
        Ms[(l,g)]=E.T@(q.T@k)@OV5@E
    for a,b in [((2,1),(3,5)),((3,1),(3,5)),((2,1),(3,1))]:
        X=np.linalg.solve(Ms[a],Ms[b]); ev=np.linalg.eigvals(X)
        ev=ev[np.argsort(-ev.real)]
        print(kE,a,b,'frac imag',round(float(np.abs(ev.imag).sum()/np.abs(ev).sum()),2), ev.real.round(2)[:kE])
```