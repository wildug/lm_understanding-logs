```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
lw0=W['ln1_w.0']
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Prr=np.linalg.qr(P/lw0[:,None])[0]
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
rng=np.random.default_rng(0)
Rnd=[np.linalg.qr(rng.normal(size=(384,22)))[0] for _ in range(10)]
for l in range(4):
    for j in range(6):
        M=QKB(l,j); n=np.linalg.norm(M)
        B=Prr.T@M@Prr
        frac=np.linalg.norm(B)/n; base=np.mean([np.linalg.norm(R.T@M@R)/n for R in Rnd])
        ev=np.linalg.eigvals(B); idx=np.argsort(-abs(ev))[:4]
        sa=np.linalg.norm(B+B.T)/max(np.linalg.norm(B-B.T),1e-9)
        print(f'L{l}H{j} pos-block frac {frac:.3f} (rand {base:.3f}, ratio {frac/base:4.1f}) tr/n {np.trace(B)/np.linalg.norm(B):+.2f} sym/anti {sa:.2f} eig',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]))
```