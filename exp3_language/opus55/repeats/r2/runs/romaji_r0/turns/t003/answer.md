```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def heads(l):
    out=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]; Wv=W[f'W_v.{l}'][s]; Wo=W[f'W_o.{l}'][:,s]
        out.append((Wq,Wk,Wv,Wo))
    return out
for l in range(4):
    for j,(Wq,Wk,Wv,Wo) in enumerate(heads(l)):
        B = Wq.T@Wk/8.0
        sB=np.linalg.svd(B,compute_uv=False)
        Bs=(B+B.T)/2; Ba=(B-B.T)/2
        ev=np.linalg.eigvalsh(Bs)
        OV=Wo@Wv
        sO=np.linalg.svd(OV,compute_uv=False)
        eo=np.linalg.eigvals(OV)
        # copying score: sum of eigenvalues real / sum |eig|
        cp = eo.real.sum()/np.abs(eo).sum()
        print(f'L{l}H{j} |Wq|={np.linalg.norm(Wq):.2f} |Wk|={np.linalg.norm(Wk):.2f} |Wv|={np.linalg.norm(Wv):.2f} |Wo|={np.linalg.norm(Wo):.2f} QK sv {sB[:5]} sym/anti {np.linalg.norm(Bs)/np.linalg.norm(Ba):.2f} symeig+ {ev[-3:]} symeig- {ev[:3]} trace {np.trace(B):.2f} | OV sv {sO[:4]} copy {cp:.2f}')
```