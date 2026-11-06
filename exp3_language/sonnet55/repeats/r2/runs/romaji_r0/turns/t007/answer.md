<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
for l in range(4):
    print("layer",l)
    for j in range(H):
        Wq,Wk,Wv,Wo=hm(l,j)
        M=Wq.T@Wk/8
        sv=np.linalg.svd(M,compute_uv=False)
        tr=np.trace(M)/sv.sum()
        S=(M+M.T)/2
        ev=np.linalg.eigvalsh(S)
        pos=ev[ev>0].sum(); neg=-ev[ev<0].sum()
        # top-k effective rank
        k=(sv>0.1*sv[0]).sum()
        # number of sv needed for 90% of squared energy
        cum=np.cumsum(sv**2)/np.sum(sv**2); k90=int(np.searchsorted(cum,0.9))+1
        print(f"H{j}: tr/nuc {tr:.3f}  symEig pos/neg {pos:.2f}/{neg:.2f}  #sv>10%: {k}  k90 {k90}  top sv {sv[:2]}")
```