```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def topout(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return U[:,:k]
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
E=topin(np.hstack([topin(hm[(0,1)][3]@hm[(0,1)][2],20),topin(hm[(0,5)][3]@hm[(0,5)][2],20)]).T,28)
OV5=hm[(0,5)][3]@hm[(0,5)][2]; A5=topout(OV5,25)
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False); R=U[:,1:28]
def frac_in(M,B): return float(np.linalg.norm(M@B)**2/np.linalg.norm(M)**2)
for l in range(1,4):
    for g in range(6):
        q,k,v,o=hm[(l,g)]
        QK=q.T@k
        blk=np.linalg.norm(E.T@QK@A5)**2/np.linalg.norm(QK)**2
        M=E.T@QK@OV5@E; ev=np.linalg.eigvals(M)
        posfrac=float(ev.real.sum()/np.abs(ev).sum())
        print(f'L{l}H{g} QK block E(q)xA5(k) frac={blk:.3f}  q-in-E={frac_in(q,E):.2f} k-in-A5={frac_in(k,A5):.2f} v-in-E={frac_in(v,E):.2f} o-out-in-R={frac_in(o.T,R):.2f} eigpos={posfrac:+.2f}')
print('random expectations: E',28/384,'A5',25/384,'R',27/384)
```