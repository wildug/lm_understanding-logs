```python
import numpy as np
hd=64
def head_mats(l,j):
    s=slice(j*hd,(j+1)*hd)
    g=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g
    Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
print("layer head | QKfro QKtr/nuc QKsymfrac | OVfro OVtr/nuc OVposeigfrac")
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head_mats(l,j)
        QK=Wq.T@Wk/8.0
        OV=Wo@Wv
        sq=np.linalg.svd(QK,compute_uv=False)
        so=np.linalg.svd(OV,compute_uv=False)
        sym=np.linalg.norm(QK+QK.T)**2/(np.linalg.norm(QK+QK.T)**2+np.linalg.norm(QK-QK.T)**2)
        ev=np.linalg.eigvals(OV)
        ev2=np.linalg.eigvals(QK)
        print(l,j,"| %.1f %.3f %.2f | %.1f %.3f %.2f | QKev re/abs %.2f"%(np.linalg.norm(QK),np.trace(QK)/sq.sum(),sym,np.linalg.norm(OV),np.trace(OV)/so.sum(),ev.real.clip(0).sum()/np.abs(ev).sum(), ev2.real.sum()/np.abs(ev2).sum()), " top sv QK",np.round(sq[:4],1)," OV",np.round(so[:4],1))
```