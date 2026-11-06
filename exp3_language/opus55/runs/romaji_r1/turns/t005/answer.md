```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def heads(l):
    g=W[f'ln1_w.{l}']; out=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g; Wo=W[f'W_o.{l}'][:,s]
        out.append(dict(QK=Wq.T@Wk/8.0, OV=Wo@Wv))
    return out
Hs=[heads(l) for l in range(4)]
# output subspaces of earlier heads, multiply by next LN gain? ignore
def outsub(OV,r):
    U,S,Vt=np.linalg.svd(OV); return U[:,:r]
for r in [2,10,25]:
    print(f"=== r={r}, random expectation {r/384:.3f}")
    for L in range(1,4):
        for kind in ['K','Q']:
            rows=[]
            for a in range(6):
                QK=Hs[L][a]['QK']
                row=[]
                for E in range(L):
                    for b in range(6):
                        U=outsub(Hs[E][b]['OV'],r)
                        if kind=='K': f=np.linalg.norm(QK@U)**2/np.linalg.norm(QK)**2
                        else: f=np.linalg.norm(QK.T@U)**2/np.linalg.norm(QK)**2
                        row.append(f)
                rows.append(row)
            print(f"L{L} {kind}-side energy in earlier heads' output subspaces (cols: L0H0..L0H5, L1H0.. etc)")
            print(np.array(rows))
```