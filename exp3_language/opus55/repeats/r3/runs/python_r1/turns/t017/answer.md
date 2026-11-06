```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
E=topin(np.hstack([topin(hm[(0,1)][3]@hm[(0,1)][2],20),topin(hm[(0,5)][3]@hm[(0,5)][2],20)]).T,28)
OV5=hm[(0,5)][3]@hm[(0,5)][2]
def eigpos(M):
    ev=np.linalg.eigvals(M); return float(ev.real.sum()/np.abs(ev).sum())
rng=np.random.default_rng(1)
heads=[(2,1),(3,1),(3,5),(3,0),(2,2)]
for (l,g) in heads:
    q,k,v,o=hm[(l,g)]; QK=q.T@k
    # full-space eigen positivity of QK@OV5 (no subspace)
    full=eigpos(QK@OV5)
    rnd=[eigpos(np.linalg.qr(rng.standard_normal((384,28)))[0].T@QK@OV5@np.linalg.qr(rng.standard_normal((384,28)))[0]) for _ in range(5)]
    F=np.linalg.qr(rng.standard_normal((384,28)))[0]
    rnd_same=[eigpos(F.T@QK@OV5@F) for F in [np.linalg.qr(rng.standard_normal((384,28)))[0] for _ in range(20)]]
    others=[eigpos(E.T@QK@(hm[(0,h)][3]@hm[(0,h)][2])@E) for h in range(6)]
    print(f'L{l}H{g} full={full:+.2f} randsub mean={np.mean(rnd_same):+.2f} sd={np.std(rnd_same):.2f} with OV of L0 heads 0..5:', ' '.join(f'{x:+.2f}' for x in others))
```